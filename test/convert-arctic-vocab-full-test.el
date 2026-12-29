;;; convert-arctic-vocab-full-test.el --- Arctic full vocab parity -*- lexical-binding: t; -*-
(require 'json)
(require 'cl-lib)
(require 'nl-llm-convert-arctic)

(defun convert-arctic-vocab-test--first-diff (left right)
  "Return first unequal list index in LEFT and RIGHT, or nil when equal."
  (let ((index 0) (limit (min (length left) (length right))))
    (while (and (< index limit) (equal (nth index left) (nth index right)))
      (setq index (1+ index)))
    (unless (and (= index (length left)) (= index (length right))) index)))

(let* ((file (getenv "CONVERT_ARCTIC_VOCAB_FULL_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-arctic-create-vocab
                    (gethash "model_dir" case) (gethash "hparams" case)))
           (actual-tokens (append (plist-get actual :tokens) nil))
           (actual-scores (append (plist-get actual :scores) nil))
           (actual-types (append (plist-get actual :types) nil)))
      (let* ((expected-tokens (gethash "tokens" case))
             (expected-scores (gethash "scores" case))
             (expected-types (gethash "types" case))
             (token-diff (convert-arctic-vocab-test--first-diff
                          actual-tokens expected-tokens))
             (score-diff (convert-arctic-vocab-test--first-diff
                          actual-scores expected-scores))
             (type-diff (convert-arctic-vocab-test--first-diff
                         actual-types expected-types)))
        (when (or token-diff score-diff type-diff
                  (/= (length actual-tokens) (length expected-tokens)))
          (error "Arctic vocabulary mismatch in %s token@%S %S/%S score@%S %S/%S type@%S %S/%S lens %d/%d"
                 (gethash "name" case)
                 token-diff (and token-diff (nth token-diff actual-tokens))
                 (and token-diff (nth token-diff expected-tokens))
                 score-diff (and score-diff (nth score-diff actual-scores))
                 (and score-diff (nth score-diff expected-scores))
                 type-diff (and type-diff (nth type-diff actual-types))
                 (and type-diff (nth type-diff expected-types))
                 (length actual-tokens) (length expected-tokens))))
      (setq count (1+ count))))
  (princ (format "Arctic full vocabulary parity: %d cases\n" count)))
;;; convert-arctic-vocab-full-test.el ends here
