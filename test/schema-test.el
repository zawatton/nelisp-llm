;;; schema-test.el --- JSON Schema conversion tests -*- lexical-binding: t; -*-

(require 'nl-llm-schema)
(load-file "test/fixtures/schema-reference-fixture.el")

(let (mismatches)
  (dolist (row nl-llm-schema-reference-fixture)
    (let ((actual nil) (success t))
      (condition-case nil
          (setq actual (nl-llm-schema-to-grammar (nth 1 row)))
        (error (setq success nil)))
      (unless (and (eq success (nth 2 row))
                   (or (not success) (equal actual (nth 3 row))))
        (push (car row) mismatches))))
  (when mismatches
    (error "Schema reference mismatches (%d): %s"
           (length mismatches) (mapconcat #'identity (nreverse mismatches) ", "))))

(princ (format "schema reference fixture passed: %d cases\n"
               (length nl-llm-schema-reference-fixture)))
;;; schema-test.el ends here
