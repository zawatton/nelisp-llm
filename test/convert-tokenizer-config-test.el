;;; convert-tokenizer-config-test.el --- tokenizer config parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(defun convert-tokenizer-config-test-map-equal (expected actual)
  (and (= (hash-table-count expected) (if actual (hash-table-count actual) 0))
       (let ((same t))
         (maphash (lambda (key value)
                    (unless (and actual (equal (gethash key actual 'missing) value))
                      (setq same nil))) expected)
         same)))

(defun convert-tokenizer-config-test-value-equal (left right)
  (cond
   ((and (hash-table-p left) (hash-table-p right))
    (and (= (hash-table-count left) (hash-table-count right))
         (let ((same t) (missing (make-symbol "missing")))
           (maphash (lambda (key value)
                      (unless (and (not (eq (gethash key right missing) missing))
                                   (convert-tokenizer-config-test-value-equal
                                    value (gethash key right)))
                        (setq same nil))) left)
           same)))
   ((and (consp left) (consp right))
    (and (convert-tokenizer-config-test-value-equal (car left) (car right))
         (convert-tokenizer-config-test-value-equal (cdr left) (cdr right))))
   (t (equal left right))))

(let* ((file (getenv "CONVERT_TOKENIZER_CONFIG_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (vocab (nl-llm-convert-special-vocab-create (gethash "limit" case)))
           (config (gethash "config" case)))
      (setf (nl-llm-convert-special-vocab-special-token-types vocab) (gethash "types" case))
      (nl-llm-convert-special-vocab-apply-tokenizer-config
       vocab config
       (if (eq (gethash "tokenizer_present" case) :false) nil (gethash "added" case))
       (gethash "tokenizer_present" case))
      (let* ((actual-ids (nl-llm-convert-special-vocab-special-token-ids vocab))
             (actual-add (nl-llm-convert-special-vocab-add-special-token vocab))
             (actual-clean (or (nl-llm-convert-special-vocab-clean-spaces vocab) :null))
             (actual-chat (nl-llm-convert-special-vocab-chat-template vocab))
             (wanted-chat (gethash "chat" expected))
             (chat-matches (if (or (eq wanted-chat :null) (null wanted-chat))
                               (or (eq actual-chat :null) (null actual-chat))
                             (convert-tokenizer-config-test-value-equal actual-chat wanted-chat)))
             (wanted-clean (or (gethash "clean" expected) :null)))
        (unless (and (convert-tokenizer-config-test-map-equal (gethash "ids" expected) actual-ids)
                     (convert-tokenizer-config-test-map-equal (gethash "add" expected) actual-add)
                     (equal actual-clean wanted-clean)
                     chat-matches)
          (setq failed (1+ failed))
          (when (< failed 6)
            (princ (format "Tokenizer config mismatch %S expected=%S ids=%S add=%S clean=%S chat=%S\n"
                           (gethash "source" case) expected actual-ids actual-add
                           actual-clean actual-chat)))))))
  (when (> failed 0) (error "%d tokenizer config cases failed" failed))
  (princ (format "Tokenizer config parity: %d cases\n" (length cases))))
;;; convert-tokenizer-config-test.el ends here
