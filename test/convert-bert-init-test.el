;;; convert-bert-init-test.el --- BERT initializer parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-bert-init-test--labels (case)
  "Build the Lisp representation of CASE's generated id2label input."
  (pcase (gethash "labels_kind" case)
    ("none" nil)
    ("false" :false)
    ("list" (vconcat (gethash "labels_value" case)))
    ("string" (gethash "labels_value" case))
    ("mapping"
     (let ((labels (make-hash-table :test 'equal)))
       (dolist (entry (gethash "entries" case))
         (puthash (if (equal (gethash "key_type" entry) "int")
                      (gethash "key" entry) (gethash "key" entry))
                  (gethash "value" entry) labels))
       labels))))

(defun convert-bert-init-test--encoded (value)
  "Return a canonical type and payload encoding for normalized VALUE."
  (cond ((eq value :false) '("false" nil))
        ((null value) '("none" nil))
        ((hash-table-p value)
         (let (entries)
           (maphash (lambda (key item)
                      (push (list (if (integerp key) "int" "str") key item) entries)) value)
           (list "mapping"
                 (sort entries
                       (lambda (a b)
                         (let ((ka (format "%s:%s" (car a) (cadr a)))
                               (kb (format "%s:%s" (car b) (cadr b))))
                           (string< ka kb)))))))
        ((or (vectorp value) (consp value))
         (list "list" (append value nil)))
        ((stringp value) (list "string" value))
        (t (list "other" value))))

(let* ((file (getenv "CONVERT_BERT_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case error-data
                       (convert-bert-init-test--encoded
                        (nl-llm-convert-bert-classifier-labels
                         (convert-bert-init-test--labels case)))
                     (error (error-message-string error-data))))
           (raw-error (gethash "expected_error" case))
           (expected-error (unless (eq raw-error :null) raw-error))
           (kind (gethash "expected_kind" case))
           (expected
            (cond ((equal kind "mapping")
                   (list "mapping"
                         (sort (mapcar (lambda (entry)
                                         (list (gethash "key_type" entry)
                                               (gethash "key" entry)
                                               (gethash "value" entry)))
                                       (gethash "expected_entries" case))
                               (lambda (a b)
                                 (string< (format "%s:%s" (car a) (cadr a))
                                          (format "%s:%s" (car b) (cadr b)))))))
                  ((equal kind "list")
                   (list "list" (gethash "expected_value" case)))
                  ((equal kind "string")
                   (list "string" (gethash "expected_value" case)))
                  (t (list kind nil)))))
      (unless (if expected-error
                  (equal actual expected-error)
                (equal actual expected))
        (error "BERT initializer mismatch in %s: %S != %S"
               (gethash "name" case) actual
               (if expected-error expected-error expected)))
      (setq count (1+ count))))
  (princ (format "BERT initializer parity: %d cases\n" count)))
;;; convert-bert-init-test.el ends here
