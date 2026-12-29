;;; gguf-override-test.el --- reference tests for GGUF metadata overrides -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-gguf)

(let* ((rows (with-temp-buffer
               (insert-file-contents "test/fixtures/gguf-override-reference.json")
               (json-parse-buffer :array-type 'list :object-type 'alist)))
       (failed 0))
  (dolist (row rows)
    (let* ((spec (alist-get 'spec row))
           (expected (eq (alist-get 'accepted row) t))
           (actual (condition-case nil
                       (progn (nl-llm-gguf-parse-overrides spec) t)
                     (error nil))))
      (unless (eq expected actual)
        (setq failed (1+ failed))
        (princ (format "override mismatch: %S expected=%S actual=%S\n"
                       spec expected actual)))))
  (let* ((file "test/fixtures/gguf-metadata.gguf")
         (gguf (nl-llm-gguf-open file
                                 "test.bool=bool:false,test.i32=int:17,test.f32=float:2.5,test.string=str:changed,test.i32=int:99")))
    (unless (and (null (nl-llm-gguf-get gguf "test.bool" 'bool))
                 (= (nl-llm-gguf-get gguf "test.i32" 'int) 17)
                 (= (nl-llm-gguf-get gguf "test.f32" 'float) 2.5)
                 (equal (nl-llm-gguf-get gguf "test.string" 'str) "changed")
                 (= (nl-llm-gguf-get gguf "test.i32" 'float) -2000000000))
      (setq failed (1+ failed))
      (princ "override lookup mismatch\n")))
  (when (> failed 0) (error "%d override mismatches" failed))
  (princ (format "GGUF overrides: %d b13726 cases and lookup passed\n" (length rows))))
