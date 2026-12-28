;;; sampler-test.el --- sampler API checks -*- lexical-binding: t; -*-
(load (expand-file-name "../lisp/nl-llm-sampler.el"
                        (file-name-directory (or load-file-name buffer-file-name default-directory))) nil t)

(defvar sampler-test-failures 0)
(defvar sampler-test-dist-count 0)
(defvar sampler-test-dyn-count 0)
(defun sampler-test-check (name ok &optional extra)
  (unless ok (setq sampler-test-failures (1+ sampler-test-failures)))
  (princ (format "%-42s %s  %s\n" name (if ok "PASS" "FAIL") (or extra ""))))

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

(let ((file (expand-file-name "fixtures/sampler-reference.tsv"
                              (file-name-directory (or load-file-name buffer-file-name default-directory)))))
  (with-temp-buffer
    (insert-file-contents file)
    (dolist (row (split-string (buffer-string) "\n" t))
      (let* ((columns (split-string row "|"))
             (mode (nth 0 columns)) (logits (vconcat (mapcar #'string-to-number
                                                              (split-string (nth 1 columns) ","))))
             (top-k (and (string-prefix-p "top-k:" mode)
                         (string-to-number (substring mode 6))))
             (support-p (string-prefix-p "support-" mode))
             (samplers (cond (top-k "top-k; greedy")
                             ((string-prefix-p "dist:" mode) "dist")
                             ((string-prefix-p "dyn:" mode) "temp-ext; dist")
                             ((string-prefix-p "support-top-p:" mode) "top-p")
                             ((string-prefix-p "support-min-p:" mode) "min-p")
                             ((string-prefix-p "support-typical:" mode) "typical")
                             ((string-prefix-p "support-sigma:" mode) "top-n-sigma")
                             ((string-prefix-p "support-xtc:" mode) "xtc")
                             ((string-prefix-p "support-temp:" mode) "temp")
                             (t "greedy")))
             (p0 (and (or (string-prefix-p "support-top-p:" mode)
                          (string-prefix-p "support-min-p:" mode)
                          (string-prefix-p "support-typical:" mode)
                          (string-prefix-p "support-temp:" mode))
                      (string-match "[0-9.]+" mode)
                      (string-to-number (match-string 0 mode))))
             (keep (and (or (string-prefix-p "support-top-p:" mode)
                            (string-prefix-p "support-min-p:" mode)
                            (string-prefix-p "support-typical:" mode))
                        (string-match ":[0-9]+$" mode)
                        (string-to-number (substring (match-string 0 mode) 1))))
             (temperature (and (string-prefix-p "support-temp:" mode) p0))
             (dyn-fields (and (string-prefix-p "dyn:" mode) (split-string mode ":")))
             (xtc-fields (and (string-prefix-p "support-xtc:" mode) (split-string mode ":")))
             (params (append `(:samplers ,samplers)
                             (when top-k (list :top-k top-k))
                             (when (string-prefix-p "dist:" mode)
                               (list :seed (string-to-number (substring mode 5))))
                             (when dyn-fields
                               (list :temperature (string-to-number (nth 1 dyn-fields))
                                     :dynamic-temperature-range (string-to-number (nth 2 dyn-fields))
                                     :dynamic-temperature-exponent (string-to-number (nth 3 dyn-fields))
                                     :seed (string-to-number (nth 4 dyn-fields))))
                             (when p0 (list (cond ((string-prefix-p "support-min-p:" mode) :min-p)
                                                  ((string-prefix-p "support-typical:" mode) :typical-p)
                                                  (t :top-p)) p0))
                             (when keep (list :min-keep keep))
                             (when (string-prefix-p "support-sigma:" mode)
                               (list :top-n-sigma (string-to-number (substring mode 14))))
                             (when xtc-fields
                               (list :xtc-probability (string-to-number (nth 1 xtc-fields))
                                     :xtc-threshold (string-to-number (nth 2 xtc-fields))
                                     :min-keep (string-to-number (nth 3 xtc-fields))
                                     :seed (string-to-number (nth 4 xtc-fields))))
                             (when temperature (list :temperature temperature))))
             (sampler (nl-llm-sampler-make params))
             (actual (if support-p
                         (mapcar #'cdr (cl-remove-if-not
                                        (lambda (x) (> (car x) 0.0))
                                        (nl-llm-sampler-probs sampler logits (length logits))))
                       (nl-llm-sampler-sample sampler logits)))
             (expected (if support-p
                           (if (string-empty-p (nth 2 columns)) nil
                             (mapcar #'string-to-number (split-string (nth 2 columns) ",")))
                         (string-to-number (nth 2 columns)))))
        (let ((ok (if support-p (equal (sort actual #'<) (sort expected #'<))
                    (= actual expected))))
          (if (or (string-prefix-p "dist:" mode) dyn-fields)
              (progn
                (if dyn-fields
                    (setq sampler-test-dyn-count (1+ sampler-test-dyn-count))
                  (setq sampler-test-dist-count (1+ sampler-test-dist-count)))
                (unless ok (sampler-test-check (format "b13726 %s %s" mode (nth 1 columns)) nil
                                               (format "got %S expected %S" actual expected))))
            (sampler-test-check (format "b13726 %s %s" mode (nth 1 columns)) ok
                                (unless ok (format "got %S expected %S params %S" actual expected params)))))))))

(princ (format "b13726 dist cases: %d; seeds: 0..%d\n"
               sampler-test-dist-count (1- sampler-test-dist-count)))
(princ (format "b13726 dynamic-temperature cases: %d\n" sampler-test-dyn-count))

(when (> sampler-test-failures 0) (error "%d sampler checks failed" sampler-test-failures))
(princ "sampler checks complete\n")
;;; sampler-test.el ends here
