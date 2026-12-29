;;; convert-vocab-json-test.el --- GPT-2 tokenizer.json parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_VOCAB_JSON_CASE"))
       (case (with-temp-buffer
               (insert-file-contents file)
               (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (data (nl-llm-convert-vocab-load-bpe-json
              (gethash "tokenizer_json" case)))
       (hash (nl-llm-convert-vocab-base-pre-hash (plist-get data :vocab)))
       (pre (nl-llm-convert-vocab-base-pre (plist-get data :vocab))))
  (unless (and (equal hash (gethash "hash" case))
               (equal pre (gethash "expected" case)))
    (error "tokenizer.json pre-tokenizer mismatch: hash=%s pre=%s" hash pre))
  (princ (format "GPT-2 tokenizer.json parity: %s, %d check IDs, %d tokens, %d merges\n"
                 pre (gethash "id_count" case) (length (plist-get data :tokens))
                 (length (plist-get data :merges))))
  (let ((count 0))
    (dolist (synthetic (gethash "synthetic" case))
      (let* ((decode (gethash "decode" synthetic))
             (built (nl-llm-convert-vocab-load-bpe-json
                     (gethash "tokenizer_json" synthetic)
                     (gethash "size" synthetic)
                     (lambda (token) (gethash token decode token)))))
        (unless (and (equal (plist-get built :tokens) (gethash "tokens" synthetic))
                     (equal (plist-get built :types) (gethash "types" synthetic)))
          (error "added-token JSON assembly mismatch at case %d" count)))
      (setq count (1+ count)))
    (princ (format "added-token tokenizer.json parity: %d source-loop cases\n" count))))
;;; convert-vocab-json-test.el ends here
