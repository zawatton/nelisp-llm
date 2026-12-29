;;; gguf-new-writer-test.el --- byte compare new GGUF writer -*- lexical-binding: t; -*-
(require 'nl-llm-gguf-write)
(let ((out "/tmp/gguf-new-writer.gguf")
      (expected "test/fixtures/gguf-writer-reference.gguf"))
  (nl-llm-gguf-write-new
   out '(("general.architecture" 8 "test")
         ("sample.u16" 2 513)
         ("sample.flag" 7 t)
         ("sample.text" 8 "reference λ")))
  (unless (equal (nl-llm-gguf--read expected 0 (file-attribute-size (file-attributes expected)))
                 (nl-llm-gguf--read out 0 (file-attribute-size (file-attributes out))))
    (error "new writer bytes differ from b13726 GGUFWriter"))
  (delete-file out)
  (princ "new metadata writer matches b13726 bytes\n"))
