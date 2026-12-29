;;; convert-special-vocab-normalizer-test.el --- tokenizer metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_SPECIAL_VOCAB_NORMALIZER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((vocab (nl-llm-convert-special-vocab-create))
           (normalizer (gethash "normalizer" case))
           (pretokenizer (gethash "pretokenizer" case))
           (expected (gethash "expected" case)))
      (unless (eq normalizer :null)
        (nl-llm-convert-special-vocab-parse-normalizer vocab normalizer))
      (unless (eq pretokenizer :null)
        (nl-llm-convert-special-vocab-parse-pre-tokenizer vocab pretokenizer))
      (let ((actual (list (or (nl-llm-convert-special-vocab-normalizer-nfc vocab) :null)
                          (or (nl-llm-convert-special-vocab-normalizer-lowercase vocab) :null)
                          (or (nl-llm-convert-special-vocab-normalizer-strip-accents vocab) :null)
                          (or (nl-llm-convert-special-vocab-metaspace-prepend-scheme vocab) :null)))
            (wanted (list (gethash "nfc" expected) (gethash "lowercase" expected)
                          (gethash "strip_accents" expected) (gethash "scheme" expected))))
        (unless (equal actual wanted)
          (setq failed (1+ failed))
          (when (< failed 6)
            (princ (format "Tokenizer metadata mismatch %S actual=%S expected=%S\n"
                           (gethash "source" case) actual wanted)))))))
  (when (> failed 0) (error "%d tokenizer metadata cases failed" failed))
  (princ (format "SpecialVocab tokenizer metadata parity: %d cases\n" (length cases))))
;;; convert-special-vocab-normalizer-test.el ends here
