;;; nl-llm-http.el --- Small HTTP/1.1 support for nl-llm -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
;; The wire implementation is an Elisp adaptation for Emacs network processes.

;;; Code:

(require 'cl-lib)

(defconst nl-llm-http-header-limit (* 32 1024) "Maximum request header size.")
(defconst nl-llm-http-body-limit (* 16 1024 1024) "Maximum request body size.")

(defun nl-llm-http--header-value (headers name)
  "Return the value of NAME in parsed HEADERS, case insensitively."
  (cdr (assoc-string name headers t)))

(defun nl-llm-http-parse (buffer)
  "Parse one complete HTTP request at the start of BUFFER.
Return (METHOD TARGET VERSION HEADERS BODY BYTES), nil if incomplete,
or signal `nl-llm-http-error' for malformed or oversized requests."
  (let ((split (string-match "\r?\n\r?\n" buffer)))
    (when (> (or split (length buffer)) nl-llm-http-header-limit)
      (signal 'nl-llm-http-error '("headers too large")))
    (when split
      (let* ((head (substring buffer 0 split))
             (lines (split-string head "\r?\n" t))
             (parts (split-string (car lines) " +" t))
             (headers nil) (body-start (+ split (if (eq (aref buffer split) ?\r) 4 2))))
        (unless (= (length parts) 3) (signal 'nl-llm-http-error '("bad request line")))
        (dolist (line (cdr lines))
          (let ((colon (string-match ":" line)))
            (unless colon (signal 'nl-llm-http-error '("bad header")))
            (push (cons (downcase (substring line 0 colon))
                        (string-trim (substring line (1+ colon)))) headers)))
        (setq headers (nreverse headers))
        (let ((length-values (cl-loop for header in headers
                                      when (equal (car header) "content-length")
                                      collect (cdr header))))
          (when (and (cdr length-values)
                     (not (cl-every (lambda (value) (equal value (car length-values)))
                                    (cdr length-values))))
            (signal 'nl-llm-http-error '("conflicting content lengths"))))
        (let* ((transfer (nl-llm-http--header-value headers "transfer-encoding"))
               (length-text (nl-llm-http--header-value headers "content-length"))
               (size (string-to-number (or length-text "0"))))
          (when (and length-text
                     (not (string-match-p "\\`[0-9]+\\'" length-text)))
            (signal 'nl-llm-http-error '("invalid content length")))
          (when (and transfer (not (string-match-p "chunked" transfer)))
            (signal 'nl-llm-http-error '("unsupported transfer encoding")))
          (when (and transfer length-text)
            (signal 'nl-llm-http-error '("both transfer-encoding and content-length")))
          (when (> size nl-llm-http-body-limit)
            (signal 'nl-llm-http-error '("body too large")))
          (let ((decoded (if (and transfer (string-match-p "chunked" transfer))
                             (nl-llm-http--decode-chunks buffer body-start)
                           (when (<= (+ body-start size) (length buffer))
                             (cons (substring buffer body-start (+ body-start size))
                                   (+ body-start size))))))
            (when decoded
              (list (nth 0 parts) (nth 1 parts) (nth 2 parts) headers
                    (car decoded) (cdr decoded)))))))))

(defun nl-llm-http--decode-chunks (buffer start)
  "Decode chunked body in BUFFER from START; return (BODY . END) when complete."
  (let ((cursor start) chunks total done)
    (setq total 0)
    (while (and (not done) (< cursor (length buffer)))
      (let ((line-end (string-match "\r?\n" buffer cursor)))
        (when line-end
          (let* ((chunk-size (car (split-string (substring buffer cursor line-end) ";")))
                 (count (string-to-number chunk-size 16))
                 (data-start (match-end 0)))
            (unless (string-match-p "\\`[[:xdigit:]]+\\'" chunk-size)
              (signal 'nl-llm-http-error '("invalid chunk size")))
            (if (= count 0)
                (let* ((empty-start (string-match "\r?\n" buffer data-start))
                       (empty-end (and empty-start (match-end 0)))
                       (trailers-start (string-match "\r?\n\r?\n" buffer data-start))
                       (trailers-end (and trailers-start (match-end 0))))
                  (when (or (and empty-start (= empty-start data-start)) trailers-end)
                    (setq done
                          (cons (apply #'concat (nreverse chunks))
                                (if (and empty-start (= empty-start data-start))
                                    empty-end trailers-end)))))
              (when (> (+ total count) nl-llm-http-body-limit)
                (signal 'nl-llm-http-error '("body too large")))
              (when (<= (+ data-start count 2) (length buffer))
                (unless (equal (substring buffer (+ data-start count)
                                         (+ data-start count 2)) "\r\n")
                  (signal 'nl-llm-http-error '("invalid chunk terminator")))
                (push (substring buffer data-start (+ data-start count)) chunks)
                (setq total (+ total count) cursor (+ data-start count 2))))))))
    done))

(define-error 'nl-llm-http-error "HTTP request error")

(defun nl-llm-http-response (status body &optional content-type headers)
  "Format an HTTP response with STATUS and BODY."
  (let ((reason (or (cdr (assq status '((200 . "OK") (201 . "Created") (204 . "No Content")
                                         (400 . "Bad Request") (401 . "Unauthorized")
                                         (403 . "Forbidden")
                                         (404 . "Not Found") (405 . "Method Not Allowed")
                                         (408 . "Request Timeout")
                                         (413 . "Payload Too Large") (429 . "Too Many Requests")
                                         (500 . "Internal Server Error")
                                         (501 . "Not Implemented") (502 . "Bad Gateway")
                                         (503 . "Service Unavailable"))))
                    "OK")))
    (concat (format "HTTP/1.1 %d %s\r\n" status reason)
            (format "Content-Type: %s\r\n" (or content-type "application/json"))
            (format "Content-Length: %d\r\n" (string-bytes body))
            "Connection: keep-alive\r\n"
            (mapconcat (lambda (h) (format "%s: %s\r\n" (car h) (cdr h))) headers "")
            "\r\n" body)))

(provide 'nl-llm-http)
;;; nl-llm-http.el ends here
