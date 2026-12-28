;;; sampler-test.el --- sampler API checks -*- lexical-binding: t; -*-
(load (expand-file-name "../lisp/nl-llm-sampler.el"
                        (file-name-directory (or load-file-name buffer-file-name default-directory))) nil t)

(defvar sampler-test-failures 0)
(defun sampler-test-check (name ok)
  (unless ok (setq sampler-test-failures (1+ sampler-test-failures)))
  (princ (format "%-42s %s\n" name (if ok "PASS" "FAIL"))))

(let ((s (nl-llm-sampler-make '(:samplers "top-k; temp; dist" :top-k 2
                                :temperature 1.0 :seed 17))))
  (sampler-test-check "top-k support restricted to two" 
                      (<= (length (nl-llm-sampler-probs s [0.0 4.0 3.0 2.0] 9)) 2))
  (sampler-test-check "top-k argmax survives" (= (nl-llm-sampler-sample s [0.0 4.0 3.0 2.0]) 1))
  (sampler-test-check "probabilities sum to one"
                      (< (abs (- 1.0 (apply #'+ (mapcar #'car
                                                         (nl-llm-sampler-probs s [0.0 4.0 3.0 2.0] 9))))) 1e-12))
  (let ((copy (nl-llm-sampler-clone s)))
    (sampler-test-check "clone preserves state" (= (nl-llm-sampler-sample s [1.0 2.0 3.0])
                                                    (nl-llm-sampler-sample copy [1.0 2.0 3.0]))))
  (nl-llm-sampler-accept s 1)
  (sampler-test-check "accept records history" (equal (nl-llm-sampler-history s) '(1)))
  (nl-llm-sampler-reset s)
  (sampler-test-check "reset clears history" (null (nl-llm-sampler-history s))))

(let ((s (nl-llm-sampler-make '(:samplers "greedy"))))
  (sampler-test-check "greedy ties choose lowest id" (= (nl-llm-sampler-sample s [2.0 2.0 1.0]) 0)))
(let ((s (nl-llm-sampler-make '(:samplers "top-k; temp; greedy" :top-k 2 :seed 13))))
  (sampler-test-check "all-zero logits remain finite"
                      (numberp (nl-llm-sampler-sample s [0.0 0.0 0.0])))
  (sampler-test-check "large top-k candidate order" (= (nl-llm-sampler-sample s (vconcat (make-vector 149998 0.0) [1.0 2.0])) 149999)))

(when (> sampler-test-failures 0) (error "%d sampler checks failed" sampler-test-failures))
(princ "sampler checks complete\n")
;;; sampler-test.el ends here
