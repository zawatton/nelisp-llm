;;; schema-test.el --- JSON Schema conversion tests -*- lexical-binding: t; -*-

(require 'nl-llm-schema)
(load-file "test/fixtures/schema-reference-fixture.el")

(dolist (row nl-llm-schema-reference-fixture)
  (let ((actual (nl-llm-schema-to-grammar (nth 1 row))))
    (unless (equal actual (nth 2 row))
      (error "Schema reference mismatch %s: %S" (car row) actual))))

(princ "schema reference fixture passed\n")
;;; schema-test.el ends here
