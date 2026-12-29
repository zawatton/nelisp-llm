;;; grammar-bench.el --- vocabulary mask benchmark -*- lexical-binding: t; -*-

(require 'nl-llm-grammar)
(require 'benchmark)

(let* ((grammar (nl-llm-grammar-parse
                 "root ::= \"{\" space \"\\\"x\\\"\" space \":\" space [0-9]+ space \"}\"\nspace ::= [ ]*\n"))
       (state (nl-llm-grammar-start grammar))
       (state (nl-llm-grammar-accept state (encode-coding-string "{" 'utf-8 t)))
       (vocabulary (make-vector 150000 nil))
       (index 0)
       (iterations 3)
       timing)
  (while (< index 150000)
    (aset vocabulary index
          (encode-coding-string
           (format "%c%s" (+ 32 (% index 90)) (number-to-string index)) 'utf-8 t))
    (setq index (1+ index)))
  (setq timing (benchmark-run iterations
                  (nl-llm-grammar-allowed state vocabulary)))
  (princ (format "{\"scenario\":\"json-object-key\",\"pieces\":150000,\"varied\":true,\"iterations\":%d,\"milliseconds_per_token\":%.3f}\n"
                 iterations (* 1000.0 (/ (car timing) iterations)))))

;;; grammar-bench.el ends here
