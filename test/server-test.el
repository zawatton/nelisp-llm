;;; server-test.el --- HTTP and backend smoke tests -*- lexical-binding: t; -*-

(require 'ert)
(require 'nl-llm-server)

(defconst nl-llm-server-test--directory
  (file-name-directory (or load-file-name buffer-file-name))
  "Directory containing the server tests.")

(defun nl-llm-server-test--canonical-json (value)
  "Return VALUE with JSON object keys sorted recursively."
  (cond
   ((and (consp value) (keywordp (car value)))
    (let (entries)
      (while value
        (push (cons (car value) (nl-llm-server-test--canonical-json (cadr value))) entries)
        (setq value (cddr value)))
      (sort entries (lambda (left right)
                      (string< (symbol-name (car left)) (symbol-name (car right)))))))
   ((consp value) (mapcar #'nl-llm-server-test--canonical-json value))
   ((vectorp value) (mapcar #'nl-llm-server-test--canonical-json (append value nil)))
   (t value)))

(ert-deftest nl-llm-server-http-content-length ()
  (let ((request (nl-llm-http-parse "POST /health HTTP/1.1\r\nContent-Length: 2\r\n\r\nok")))
    (should (equal (nth 0 request) "POST"))
    (should (equal (nth 4 request) "ok"))))

(ert-deftest nl-llm-server-http-chunked ()
  (let ((request (nl-llm-http-parse "POST /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n\r\n")))
    (should (equal (nth 4 request) "ok"))))

(ert-deftest nl-llm-server-backend-completion ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (route (nl-llm-server--route "POST" "/v1/chat/completions" '(:messages nil) nil)))
    (should (= (car route) 200))
    (should (equal (plist-get (aref (plist-get (cadr route) :choices) 0) :finish_reason) "stop"))))

(ert-deftest nl-llm-server-reference-health-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-health.json"
                                         nl-llm-server-test--directory))
         (fixtures (json-parse-string (with-temp-buffer
                                        (insert-file-contents fixture-path)
                                        (buffer-string))
                                      :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (fixture fixtures)
      (let* ((fixture-headers (plist-get fixture :headers))
             (headers (cl-loop for tail on fixture-headers by #'cddr
                               collect (cons (substring (symbol-name (car tail)) 1)
                                             (cadr tail))))
             (route (nl-llm-server--route (plist-get fixture :method)
                                          (plist-get fixture :path) nil headers)))
        (should (= (car route) (plist-get fixture :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get fixture :body))))))))

(ert-run-tests-batch-and-exit)
