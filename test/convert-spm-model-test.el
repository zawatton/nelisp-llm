;;; convert-spm-model-test.el --- SentencePiece ModelProto parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-spm)

(let* ((file (getenv "CONVERT_SPM_MODEL_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((data (nl-llm-convert-spm-create-vocab
                  (gethash "model" case) (gethash "vocab_size" case)))
           (tokens (append (plist-get data :tokens) nil))
           (scores (append (plist-get data :scores) nil))
           (types (append (plist-get data :types) nil)))
      (unless (and (equal tokens (gethash "tokens" case))
                   (equal scores (gethash "scores" case))
                   (equal types (gethash "types" case)))
        (error "SentencePiece ModelProto mismatch at case %d" count)))
    (setq count (1+ count)))
  (princ (format "SentencePiece ModelProto parity: %d cases\n" count)))
;;; convert-spm-model-test.el ends here
