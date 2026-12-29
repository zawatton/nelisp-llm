;;; gguf-random-test.el --- broad seeded GGUF parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-gguf)

(defun gguf-random-equal (expected actual)
  "Compare EXPECTED and ACTUAL recursively without numeric tolerance."
  (cond
   ((and (vectorp expected) (vectorp actual)
         (not (stringp expected)) (not (stringp actual))
         (= (length expected) (length actual)))
    (let ((index 0) (same t))
      (while (and same (< index (length expected)))
        (setq same (gguf-random-equal (aref expected index) (aref actual index))
              index (1+ index)))
      same))
   ((and (numberp expected) (numberp actual)) (= expected actual))
   (t (equal expected actual))))

(defun gguf-random-unhex (hex)
  "Decode hexadecimal string HEX to an unibyte string."
  (let ((bytes (string-make-unibyte (make-string (/ (length hex) 2) 0))))
    (dotimes (index (length bytes))
      (aset bytes index (string-to-number (substring hex (* index 2) (+ (* index 2) 2)) 16)))
    bytes))

(let* ((dir (or (getenv "GGUF_RANDOM_DIR") "/tmp/gguf-random"))
       (files (directory-files dir nil "\\`expected-[0-9]+\\.json\\'"))
       (total 0) (seed-count 0))
  (dolist (expected-file files)
    (let* ((seed (progn (string-match "[0-9]+" expected-file)
                        (match-string 0 expected-file)))
           (fixture (expand-file-name
                     (concat "random-" seed ".gguf") dir))
           (expected (with-temp-buffer
                       (insert-file-contents (expand-file-name expected-file dir))
                       (goto-char (point-min))
                       (json-parse-buffer :object-type 'hash-table :array-type 'array
                                          :false-object nil)))
           (expected-tensors
            (with-temp-buffer
              (insert-file-contents
               (expand-file-name (concat "expected-tensors-" seed ".json") dir))
              (goto-char (point-min))
              (json-parse-buffer :object-type 'hash-table :array-type 'list)))
           (gguf (nl-llm-gguf-open fixture))
           (count 0))
      (maphash
       (lambda (key value)
         (let ((actual (nl-llm-gguf-get gguf key)))
           (unless (gguf-random-equal value actual)
             (error "seeded reference mismatch at %s: got %S expected %S"
                    key actual value))
           (setq count (1+ count))))
       expected)
      (unless (= count 192) (error "seed %s expected 192 values, got %d" seed count))
      (unless (= (length expected-tensors) 4)
        (error "seed %s expected four tensor cases, got %d" seed (length expected-tensors)))
      (dolist (item expected-tensors)
        (let* ((name (gethash "name" item))
               (tensor (nl-llm-gguf-tensor gguf name))
               (raw (nl-llm-gguf-tensor-string gguf name))
               (dims (vconcat (gethash "dims" item))))
          (unless (and tensor
                       (= (plist-get tensor :type) (gethash "type" item))
                       (equal (plist-get tensor :dims) dims)
                       (equal raw (gguf-random-unhex (gethash "bytes_hex" item))))
            (error "seed %s random tensor mismatch: %s" seed name))))
      (setq total (+ total count) seed-count (1+ seed-count))))
  (unless (= seed-count 64) (error "expected 64 random seeds, got %d" seed-count))
  (princ (format "%d values and %d tensors match b13726 across %d seeds\n"
                 total (* seed-count 4) seed-count)))

;;; gguf-random-test.el ends here
