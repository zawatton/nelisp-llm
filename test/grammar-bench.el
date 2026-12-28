;;; grammar-bench.el --- vocabulary mask benchmark -*- lexical-binding: t; -*-

(require 'nl-llm-grammar)
(require 'benchmark)

(let* ((grammar (nl-llm-grammar-parse "root ::= \"a\"\n"))
       (state (nl-llm-grammar-start grammar))
       (vocabulary (make-vector 150000 (encode-coding-string "b" 'utf-8 t)))
       (index 0)
       (iterations 30)
       timing)
  (while (< index 150000)
    (aset vocabulary index (encode-coding-string "a" 'utf-8 t))
    (setq index (+ index 10)))
  (setq timing (benchmark-run iterations
                  (nl-llm-grammar-allowed state vocabulary)))
  (princ (format "{\"pieces\":150000,\"iterations\":%d,\"milliseconds_per_token\":%.3f}\n"
                 iterations (* 1000.0 (/ (car timing) iterations)))))

;;; grammar-bench.el ends here
