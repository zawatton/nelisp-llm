;;; sampler-test.el --- sampler API checks -*- lexical-binding: t; -*-
(load (expand-file-name "../lisp/nl-llm-sampler.el"
                        (file-name-directory (or load-file-name buffer-file-name default-directory))) nil t)

(defvar sampler-test-failures 0)
(defvar sampler-test-dist-count 0)
(defvar sampler-test-dyn-count 0)
(defvar sampler-test-adaptive-count 0)
(defvar sampler-test-mirostat-count 0)
(defvar sampler-test-chain-count 0)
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
  (nl-llm-sampler-accept s 4)
  (nl-llm-sampler-accept s 5)
  (let ((copy (nl-llm-sampler-clone s)))
    (nl-llm-sampler-accept copy 6)
    (sampler-test-check "history append remains ordered and clone independent"
                        (and (equal (nl-llm-sampler-history s) '(4 5))
                             (equal (nl-llm-sampler-history copy) '(4 5 6))))))

(let* ((dense (nl-llm-sampler-make
               '(:samplers "top-k; temp; dist" :top-k 2 :temperature 0.8 :seed 73)))
       (sparse (nl-llm-sampler-make
                '(:samplers "top-k; temp; dist" :top-k 2 :temperature 0.8
                  :n-vocab 4 :seed 73)))
       (full [0.0 5.0 4.0 1.0])
       (top (cons [1 2] [5.0 4.0]))
       (same t))
  (dotimes (_ 8)
    (let ((a (nl-llm-sampler-sample dense full))
          (b (nl-llm-sampler-sample sparse top)))
      (unless (= a b) (setq same nil))
      (nl-llm-sampler-accept dense a)
      (nl-llm-sampler-accept sparse b)))
  (sampler-test-check "candidate top-k path matches dense chain" same))

(sampler-test-check "candidate input rejects chains without first top-k"
                    (condition-case nil
                        (progn
                          (nl-llm-sampler-sample
                           (nl-llm-sampler-make '(:samplers "temp; dist" :n-vocab 4))
                           (cons [0 1] [4.0 2.0]))
                          nil)
                      (error t)))

(let ((s (nl-llm-sampler-make '(:samplers "greedy"))))
  (sampler-test-check "greedy ties choose lowest id" (= (nl-llm-sampler-sample s [2.0 2.0 1.0]) 0)))
(let ((seen nil)
      (sampler (nl-llm-sampler-make
                '(:samplers "temp; greedy" :temperature 0.0
                  :grammar-mask (lambda (id) (memq id '(1 2))))))
      (prob-sampler (nl-llm-sampler-make
                     '(:samplers "temp; dist" :temperature 1.0 :seed 3
                       :grammar-mask (lambda (id) (memq id '(1 2)))))))
  (sampler-test-check "grammar mask removes disallowed greedy winner"
                      (= (nl-llm-sampler-sample sampler [9.0 1.0 2.0]) 2))
  (setq seen (nl-llm-sampler-probs prob-sampler [9.0 1.0 2.0] 9))
  (sampler-test-check "grammar mask limits reported candidates"
                      (equal (mapcar #'cdr seen) '(2 1))))
(sampler-test-check "b13726 compact sampling sequence aliases"
                    (equal (nl-llm-sampler--parse-seq "dkypsmtxiae" t)
                           '("dry" "top-k" "typical" "top-p" "top-n-sigma"
                             "min-p" "temp-ext" "xtc" "infill"
                             "adaptive-p" "penalties")))
(sampler-test-check "b13726 sampler name aliases"
                    (equal (nl-llm-sampler--parse-seq
                            "top_k;top-k;topk;typ_p;typ-p;typp;typ;temperature;temp")
                           '("top-k" "top-k" "top-k" "typical" "typical" "typical"
                             "typical" "temp-ext" "temp-ext")))
(let* ((sampler (nl-llm-sampler-make
                 '(:samplers "typ-p" :typ-p 0.4 :typical 0.4 :temp 0.2
                   :dynatemp-range 0.1 :dynatemp-exponent 1.5
                   :dynatemp-exp 1.5 :mirostat-lr 0.2 :mirostat-ent 4.0
                   :penalty-last-n 3 :penalty-repeat 1.2
                   :penalty-freq 0.3 :penalty-present 0.4)))
        (params (nl-llm-sampler-params sampler))
        (f32-equal (lambda (value expected)
                     (= (nl-llm-sampler--f32-round value)
                        (nl-llm-sampler--f32-round expected)))))
  (sampler-test-check "b13726 common sampling parameter aliases"
                      (and (funcall f32-equal (plist-get params :typical-p) 0.4)
                           (funcall f32-equal (plist-get params :temperature) 0.2)
                           (funcall f32-equal (plist-get params :dynamic-temperature-range) 0.1)
                           (funcall f32-equal (plist-get params :dynamic-temperature-exponent) 1.5)
                           (funcall f32-equal (plist-get params :mirostat-eta) 0.2)
                           (funcall f32-equal (plist-get params :mirostat-tau) 4.0)
                           (= (plist-get params :repeat-last-n) 3)
                           (funcall f32-equal (plist-get params :repeat-penalty) 1.2)
                           (funcall f32-equal (plist-get params :frequency-penalty) 0.3)
                           (funcall f32-equal (plist-get params :presence-penalty) 0.4))))

(let ((s (nl-llm-sampler-make '(:samplers "top-k; temp; greedy" :top-k 2 :seed 13))))
  (sampler-test-check "all-zero logits remain finite"
                      (numberp (nl-llm-sampler-sample s [0.0 0.0 0.0])))
  (sampler-test-check "large top-k candidate order" (= (nl-llm-sampler-sample s (vconcat (make-vector 149998 0.0) [1.0 2.0])) 149999)))

(let ((after (nl-llm-sampler-make '(:samplers "top-k; penalties" :top-k 1
                                   :presence-penalty 2.0 :temperature 0 :seed 3)))
      (before (nl-llm-sampler-make '(:samplers "penalties; top-k" :top-k 1
                                    :presence-penalty 2.0 :temperature 0 :seed 3))))
  (nl-llm-sampler-accept after 0)
  (nl-llm-sampler-accept before 0)
  (sampler-test-check "penalties follow configured chain position"
                      (and (= (nl-llm-sampler-sample after [10.0 9.0]) 0)
                           (= (nl-llm-sampler-sample before [10.0 9.0]) 1))))

(let ((file (expand-file-name "fixtures/sampler-reference.tsv"
                              (file-name-directory (or load-file-name buffer-file-name default-directory)))))
  (with-temp-buffer
    (insert-file-contents file)
    (dolist (row (split-string (buffer-string) "\n" t))
      (let* ((columns (split-string row "|"))
             (mode (nth 0 columns))
             (default-fields (and (string-prefix-p "default:" mode)
                                  (string-to-number (substring mode 8))))
             (infill-fields (and (member mode '("infill-eog" "infill-prefix"))
                                 (mapcar #'string-to-number
                                         (split-string (nth 1 columns) ":"))))
             (logits (if infill-fields
                         (let ((v (make-vector
                                   (1+ (max (car infill-fields) (cadr infill-fields)))
                                   -1000.0)))
                           (if (string= mode "infill-eog")
                               (progn (aset v (car infill-fields) 0.0)
                                      (aset v (cadr infill-fields) -0.5))
                             (aset v (car infill-fields) -0.1)
                             (aset v (cadr infill-fields) 0.0))
                           v)
                       (vconcat (mapcar #'string-to-number
                                        (split-string (nth 1 columns) ",")))))
             (top-k (and (string-prefix-p "top-k:" mode)
                         (string-to-number (substring mode 6))))
             (support-p (string-prefix-p "support-" mode))
             (dry-case (member mode '("dry-basic" "dry-single-breaker"
                                      "dry-multi-breaker")))
             (reasoning-case (member mode '("reasoning-basic" "reasoning-count"
                                            "reasoning-end")))
             (penalty-case (member mode '("penalty-off" "penalty-active"
                                          "penalty-frequency" "penalty-presence")))
             (bias-case (member mode '("logit-bias" "logit-bias-duplicates")))
             (chain-fuzz (string-prefix-p "fuzz-chain:" mode))
             (chain-fields (and (or chain-fuzz (string-prefix-p "chain:" mode))
                                (split-string mode ":")))
             (chain-seed (and chain-fields
                              (string-to-number (nth (if chain-fuzz 2 1) chain-fields))))
             (chain-variant (and chain-seed
                                 (if chain-fuzz (string-to-number (nth 1 chain-fields))
                                   (% chain-seed 4))))
             (samplers (cond (infill-fields "top-k; infill; greedy")
                             (default-fields (plist-get nl-llm-sampler--defaults :samplers))
                             ((string= mode "mirostat-mask") "mirostat")
                             (penalty-case "penalties; greedy")
                             (reasoning-case "greedy")
                             (top-k "top-k; greedy")
                             (dry-case "dry; greedy")
                             ((string-prefix-p "dist:" mode) "dist")
                             (chain-fields
                              (if chain-fuzz
                                  (aref ["top-k; typical; top-p; min-p; temp; dist"
                                         "top-k; top-p; min-p; temp; dist"
                                         "top-p; top-k; typical; temp; dist"
                                         "top-n-sigma; top-k; min-p; temp; dist"
                                         "temp; top-k; typical; top-p; dist"
                                         "typical; top-n-sigma; top-p; min-p; temp; dist"
                                         "top-k; greedy" "top-p; typical; greedy"
                                         "min-p; top-n-sigma; temp; dist"
                                         "top-p; min-p; top-k; temp; dist"
                                         "top-k; top-p; xtc; min-p; temp; dist"
                                         "penalties; top-k; temp; dist"] chain-variant)
                                "top-k; typical; top-p; min-p; temp; dist"))
                             ((string-prefix-p "dyn:" mode) "temp-ext; dist")
                             ((string-prefix-p "adaptive:" mode) "adaptive-p")
                             ((string-prefix-p "mirostat:" mode) "mirostat")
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
             (adaptive-fields (and (string-prefix-p "adaptive:" mode) (split-string mode ":")))
             (mirostat-fields (and (string-prefix-p "mirostat:" mode) (split-string mode ":")))
             (params (append `(:samplers ,samplers)
                             (when default-fields (list :seed default-fields))
                             (when (string= mode "mirostat-mask")
                               '(:mirostat 2 :mirostat-tau 5.0 :mirostat-eta 0.1
                                 :seed 17 :temperature 0.8 :logit-bias ((4 . -100.0))
                                 :ignore-eos t :eos-id 5))
                             (when reasoning-case
                               (list :reasoning-budget-tokens
                                     (cond ((string= mode "reasoning-basic") 0)
                                           ((string= mode "reasoning-count") 1) (t 4))
                                     :reasoning-budget-start '(1 2)
                                     :reasoning-budget-end '((9))
                                     :reasoning-budget-forced '(7 8)))
                             (when penalty-case
                               (list :repeat-last-n (if (string= mode "penalty-off") 0 1)
                                     :repeat-penalty (if (member mode '("penalty-frequency"
                                                                         "penalty-presence")) 1.0 2.0)
                                     :frequency-penalty (if (string= mode "penalty-frequency") 2.0 0.0)
                                     :presence-penalty (if (string= mode "penalty-presence") 2.0 0.0)))
                             (when (string= mode "logit-bias")
                               '(:logit-bias ((0 . -2.0))))
                             (when (string= mode "logit-bias-duplicates")
                               '(:logit-bias ((0 . -6.0) (0 . -6.0))))
                             (when infill-fields
                               (list :top-k 2
                                     :infill-eog-ids '(2)
                                     :infill-token-to-piece
                                     (lambda (id)
                                       (cond ((= id (cadr infill-fields))
                                              (if (string= mode "infill-eog") "hello" "AA"))
                                             ((and (string= mode "infill-prefix")
                                                   (= id (car infill-fields))) "A")
                                             (t "")))))
                             (when dry-case
                               '(:dry-multiplier 1.0 :dry-base 2.0
                                 :dry-allowed-length 2 :dry-penalty-last-n 64
                                 :dry-sequence-breakers nil))
                             (when (string= mode "dry-single-breaker")
                               (list :dry-sequence-breakers '("x")
                                     :dry-tokenizer (lambda (_text) '(1))))
                             (when (string= mode "dry-multi-breaker")
                               (list :dry-sequence-breakers '("xy")
                                     :dry-tokenizer (lambda (_text) '(1 2))))
                             (when top-k (list :top-k top-k))
                             (when (string-prefix-p "dist:" mode)
                               (list :seed (string-to-number (substring mode 5))))
                             (when chain-fields
                               (if chain-fuzz
                                   (list :seed chain-seed
                                         :top-k (% chain-seed (+ (length logits) 2))
                                         :typical-p (aref [0.0 0.4 0.7 0.9 1.0] (% chain-seed 5))
                                         :top-p (aref [0.2 0.35 0.5 0.65 0.8 0.95] (% chain-seed 6))
                                         :min-p (aref [0.0 0.03 0.08 0.15 0.3] (% chain-seed 5))
                                         :top-n-sigma (aref [0.25 0.5 1.0 2.0 3.0] (% chain-seed 5))
                                         :min-keep (% chain-seed 3)
                                         :temperature (aref [0.1 0.3 0.7 1.4] (% chain-seed 4))
                                         :xtc-probability (if (= (% chain-seed 3) 0) 1.0 0.4)
                                         :xtc-threshold 0.08
                                         :repeat-last-n 8 :repeat-penalty 1.2
                                         :frequency-penalty 0.3 :presence-penalty 0.2)
                                 (list :seed chain-seed :top-k (aref [2 3 4 99] chain-variant)
                                       :typical-p (aref [0.7 1.0 0.8 0.9] chain-variant)
                                       :top-p (aref [0.7 0.85 0.95 0.8] chain-variant)
                                       :min-p (aref [0.05 0.1 0.01 0.2] chain-variant)
                                       :min-keep 1
                                       :temperature (aref [0.7 0.8 0.6 1.2] chain-variant))))
                             (when dyn-fields
                               (list :temperature (string-to-number (nth 1 dyn-fields))
                                     :dynamic-temperature-range (string-to-number (nth 2 dyn-fields))
                                     :dynamic-temperature-exponent (string-to-number (nth 3 dyn-fields))
                                     :seed (string-to-number (nth 4 dyn-fields))))
                             (when adaptive-fields
                               (list :adaptive-target (string-to-number (nth 1 adaptive-fields))
                                     :adaptive-decay (string-to-number (nth 2 adaptive-fields))
                                     :seed (string-to-number (nth 3 adaptive-fields))))
                             (when mirostat-fields
                               (list :mirostat (string-to-number (nth 1 mirostat-fields))
                                     :mirostat-tau (string-to-number (nth 2 mirostat-fields))
                                     :mirostat-eta (string-to-number (nth 3 mirostat-fields))
                                     :seed (string-to-number (nth 4 mirostat-fields))
                                     :mirostat-m (string-to-number (nth 5 mirostat-fields))))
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
             (actual (cond
                      (penalty-case
                       (nl-llm-sampler-accept sampler 0)
                       (nl-llm-sampler-sample sampler logits))
                      (reasoning-case
                       (nl-llm-sampler-accept sampler 1)
                       (nl-llm-sampler-accept sampler 2)
                       (when (string= mode "reasoning-count")
                         (nl-llm-sampler-accept sampler 3))
                       (when (string= mode "reasoning-end")
                         (nl-llm-sampler-accept sampler 9))
                       (when (string= mode "reasoning-basic")
                         (sampler-test-check
                          "reasoning forced probability output"
                          (equal (nl-llm-sampler-probs sampler logits 4) '((7 . 1.0)))))
                       (nl-llm-sampler-sample sampler logits))
                      (dry-case
                       (dolist (id '(1 2 3 1 2 3))
                         (nl-llm-sampler-accept sampler id))
                       (nl-llm-sampler-sample sampler logits))
                      (support-p (mapcar #'cdr (cl-remove-if-not
                                                (lambda (x) (> (car x) 0.0))
                                                (nl-llm-sampler-probs sampler logits (length logits)))))
                      (adaptive-fields
                       (let ((ids nil) (step 0) (steps (string-to-number (nth 4 adaptive-fields))))
                         (while (< step steps)
                           (let ((id (nl-llm-sampler-sample sampler logits)))
                             (push id ids) (nl-llm-sampler-accept sampler id))
                           (setq step (1+ step)))
                         (nreverse ids)))
                      (mirostat-fields
                       (let ((ids nil) (step 0) (steps (string-to-number (nth 6 mirostat-fields))))
                         (while (< step steps)
                           (push (nl-llm-sampler-sample sampler logits) ids)
                           (setq step (1+ step)))
                         (nreverse ids)))
                      (chain-fuzz
                       (when (= chain-variant 11)
                         (dotimes (step (1+ (% chain-seed 3)))
                           (nl-llm-sampler-accept
                            sampler (% (+ chain-seed (* step 7)) (length logits)))))
                       (nl-llm-sampler-sample sampler logits))
                      (t (nl-llm-sampler-sample sampler logits))))
             (expected (if (or support-p adaptive-fields mirostat-fields)
                           (if (string-empty-p (nth 2 columns)) nil
                             (mapcar #'string-to-number (split-string (nth 2 columns) ",")))
                         (string-to-number (nth 2 columns)))))
          (let ((ok (cond ((or adaptive-fields mirostat-fields chain-fields) (equal actual expected))
                          (support-p (equal (sort actual #'<) (sort expected #'<)))
                          (t (= actual expected)))))
          (if (or (string-prefix-p "dist:" mode) dyn-fields adaptive-fields mirostat-fields chain-fields)
              (progn
                (cond (dyn-fields (setq sampler-test-dyn-count (1+ sampler-test-dyn-count)))
                      (adaptive-fields (setq sampler-test-adaptive-count (1+ sampler-test-adaptive-count)))
                      (mirostat-fields (setq sampler-test-mirostat-count (1+ sampler-test-mirostat-count)))
                      (chain-fields (setq sampler-test-chain-count (1+ sampler-test-chain-count)))
                      (t (setq sampler-test-dist-count (1+ sampler-test-dist-count))))
                (unless ok (sampler-test-check (format "b13726 %s %s" mode (nth 1 columns)) nil
                                               (format "got %S expected %S" actual expected))))
            (sampler-test-check (format "b13726 %s %s" mode (nth 1 columns)) ok
                                (unless ok (format "got %S expected %S params %S" actual expected params)))))))))

(princ (format "b13726 dist cases: %d; seeds: 0..%d\n"
               sampler-test-dist-count (1- sampler-test-dist-count)))
(princ (format "b13726 dynamic-temperature cases: %d\n" sampler-test-dyn-count))
(princ (format "b13726 adaptive-p cases: %d; seeds: 0..99; 8 accepted tokens each\n"
               sampler-test-adaptive-count))
(princ (format "b13726 mirostat cases: %d; seeds: 0..99; 8 tokens each\n"
               sampler-test-mirostat-count))
(princ (format "b13726 full-chain cases: %d; integer seeds: 0..1199; decimal seeds: 3500..3539\n"
               sampler-test-chain-count))

(when (> sampler-test-failures 0) (error "%d sampler checks failed" sampler-test-failures))
(princ "sampler checks complete\n")
;;; sampler-test.el ends here
