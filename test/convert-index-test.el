;;; convert-index-test.el --- HF safetensors index parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-convert-base)

(let* ((root (getenv "CONVERT_INDEX_CASE_DIR"))
       (cases-file (expand-file-name "index-cases.json" root))
       (cases (with-temp-buffer
                (insert-file-contents cases-file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (directory (expand-file-name (gethash "directory" case) root))
           (actual-error nil)
           (index (condition-case err
                      (nl-llm-convert-index-local-safetensors
                       directory (gethash "prefix" case)
                       (eq (gethash "mistral" case) t))
                    (error (setq actual-error (error-message-string err)) nil)))
           (actual-names nil)
           (actual-sources nil)
           (actual-order nil)
           (actual-data nil)
           (expected-data
            (mapcar (lambda (entry)
                      (list (gethash "name" entry)
                            (gethash "dtype" entry)
                            (gethash "shape" entry)
                            (gethash "bytes_hex" entry)))
                    (gethash "tensor_data" case))))
      (when index
        (maphash (lambda (key _value) (push key actual-names))
                 (nl-llm-convert-index-tensors index))
        (maphash (lambda (key value) (push (list key value) actual-sources))
                 (nl-llm-convert-index-source-names index))
        (setq actual-order (nl-llm-convert-index-order index))
        (nl-llm-convert-index-map-tensors
         index
         (lambda (tensor-name descriptor bytes)
           (push (list tensor-name
                       (plist-get descriptor :dtype)
                       (append (plist-get descriptor :shape) nil)
                       (mapconcat (lambda (byte) (format "%02x" byte))
                                  (string-to-list bytes) ""))
                 actual-data)))
        (setq actual-data (nreverse actual-data)))
      (if (gethash "error" case)
          (unless (equal (gethash "error" case) actual-error)
            (error "safetensors index case %s error differs: expected %S got %S"
                   name (gethash "error" case) actual-error))
        (unless (and (null actual-error)
                     (equal (gethash "tensor_names" case)
                            (sort actual-names #'string<))
                     (equal (gethash "tensor_order" case) actual-order)
                     (equal expected-data actual-data)
                     (equal (gethash "source_names" case)
                            (sort actual-sources
                                  (lambda (a b) (string< (car a) (car b))))))
          (error "safetensors index case %s differs: expected order=%S data=%S actual order=%S data=%S"
                 name (gethash "tensor_order" case) expected-data actual-order actual-data)))
      (setq count (1+ count))))
  (princ (format "safetensors index parity: %d cases\n" count)))

;;; convert-index-test.el ends here
