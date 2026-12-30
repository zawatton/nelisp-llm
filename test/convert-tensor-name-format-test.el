;;; convert-tensor-name-format-test.el --- tensor name format and match parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_TENSOR_NAME_FORMAT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((bid (gethash "bid" case))
           (bid (unless (eq bid :null) bid))
           (wrong-bid (if bid (1+ bid) 0))
           (tensor-type (gethash "tensor_type" case))
           (suffix (gethash "suffix" case))
           (name (gethash "formatted" case))
           (actual-name (nl-llm-convert-format-model-tensor-name
                         (gethash "architecture" case) tensor-type bid suffix))
           (actual-match (nl-llm-convert-match-model-tensor-name
                          (gethash "architecture" case) name tensor-type bid suffix))
           (actual-wrong (nl-llm-convert-match-model-tensor-name
                          (gethash "architecture" case) name tensor-type wrong-bid suffix)))
      (unless (and (equal actual-name name)
                   (eq (and actual-match t) (if (eq (gethash "match" case) :false) nil t))
                   (eq (and actual-wrong t) (if (eq (gethash "wrong_bid_match" case) :false) nil t)))
        (error "tensor name format/match mismatch in %s: %S / %S"
               (gethash "name" case)
               (list actual-name actual-match actual-wrong)
               (list name (gethash "match" case) (gethash "wrong_bid_match" case))))
      (setq count (1+ count))))
  (princ (format "ModelBase tensor name format/match parity: %d cases\n" count)))

;;; convert-tensor-name-format-test.el ends here
