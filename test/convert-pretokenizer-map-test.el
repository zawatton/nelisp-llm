;;; convert-pretokenizer-map-test.el --- BPE pre-tokenizer hash parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_PRETOKENIZER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((hash (gethash "hash" case))
           (expected (gethash "expected" case))
           (actual (nl-llm-convert-pretokenizer-from-hash hash)))
      (unless (equal actual (or expected :null))
        (setq failed (1+ failed))
        (when (< failed 6)
          (princ (format "Pre-tokenizer hash mismatch %S: %S != %S\n"
                         (gethash "source" case) actual expected))))))
  (when (> failed 0) (error "%d pre-tokenizer hash cases failed" failed))
  (princ (format "Pre-tokenizer hash parity: %d cases\n" (length cases))))
;;; convert-pretokenizer-map-test.el ends here
