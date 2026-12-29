;;; nl-llm-sampler.el --- llama.cpp style token sampling -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Code:

(require 'cl-lib)

(cl-defstruct (nl-llm-sampler (:constructor nl-llm-sampler--create))
  params history history-tail history-reverse history-length
  logit-bias-map
  rng xtc-rng adaptive-rng mirostat-rng
  adaptive-weighted adaptive-total adaptive-pending-id adaptive-pending-index adaptive-original-probs
  mirostat-mu reasoning-state reasoning-remaining reasoning-force-pos)

(defconst nl-llm-sampler--defaults
  '(:seed #xffffffff :top-k 40 :top-p 0.95 :min-p 0.05 :typical-p 1.0
    :temperature 0.8 :repeat-last-n 64 :repeat-penalty 1.0
    :frequency-penalty 0.0 :presence-penalty 0.0 :min-keep 0
    :ignore-eos nil :eos-id nil :logit-bias nil :grammar-mask nil
    :samplers "penalties; dry; top-n-sigma; top-k; typical; top-p; min-p; xtc; temp; dist"
    :sampling-seq nil :n-vocab nil :dynamic-temperature-range 0.0
    :dynamic-temperature-exponent 1.0 :top-n-sigma -1.0
    :xtc-probability 0.0 :xtc-threshold 0.1
    :adaptive-target -1.0 :adaptive-decay 0.9
    :mirostat 0 :mirostat-tau 5.0 :mirostat-eta 0.1 :mirostat-m 100
    :dry-multiplier 0.0 :dry-base 1.75 :dry-allowed-length 2
    :dry-penalty-last-n 64 :dry-sequence-breakers '("\n" ":" "\"" "*")
    :dry-tokenizer nil :infill-eog-ids nil :infill-eot-id nil
    :infill-token-to-piece nil :reasoning-budget-tokens -1
    :reasoning-budget-start nil :reasoning-budget-end nil
    :reasoning-budget-forced nil :reasoning-token-to-piece nil))

(defun nl-llm-sampler--make-bias-map (biases)
  "Build a token-id lookup table from BIASES."
  (let ((map (make-hash-table :test 'eql)))
    (dolist (bias biases)
      (puthash (car bias) (+ (gethash (car bias) map 0.0) (cdr bias)) map))
    map))

(defun nl-llm-sampler--parse-seq (sequence &optional chars)
  "Parse llama.cpp SEQUENCE names or compact sampler CHARS."
  (let ((aliases '( ("d" . "dry") ("k" . "top-k") ("y" . "typical")
                    ("p" . "top-p") ("s" . "top-n-sigma") ("m" . "min-p")
                    ("t" . "temp-ext") ("x" . "xtc") ("i" . "infill")
                    ("e" . "penalties") ("a" . "adaptive-p")
                    ("top_k" . "top-k") ("topk" . "top-k")
                    ("top_p" . "top-p") ("topp" . "top-p") ("nucleus" . "top-p")
                    ("top_n_sigma" . "top-n-sigma") ("topnsigma" . "top-n-sigma")
                    ("typ_p" . "typical") ("typ-p" . "typical")
                    ("typp" . "typical") ("typ" . "typical")
                    ("min_p" . "min-p") ("minp" . "min-p")
                    ("temperature" . "temp-ext") ("temp" . "temp-ext")
                    ("adaptive_p" . "adaptive-p") ("adaptivep" . "adaptive-p"))))
    (cond
     ((stringp sequence)
      (if chars
          (mapcar (lambda (c) (or (cdr (assoc (char-to-string c) aliases)) "unknown"))
                  (string-to-list sequence))
        (mapcar (lambda (name)
                  (let ((lower (downcase name)))
                    (or (cdr (assoc lower aliases)) lower)))
                (split-string sequence "[;,[:space:]]+" t))))
     ((listp sequence) sequence)
     (t nil))))

;;;###autoload
(defun nl-llm-sampler-make (plist)
  "Create a sampler from llama.cpp style parameter PLIST."
  (let* ((p (copy-sequence nl-llm-sampler--defaults))
         (tail plist))
    (while tail
      (let* ((key (pop tail))
             (value (pop tail))
             (canonical (or (cdr (assq key
                                       '((:typ-p . :typical-p)
                                         (:typical . :typical-p)
                                         (:temp . :temperature)
                                         (:dynatemp-range . :dynamic-temperature-range)
                                         (:dynatemp-exponent . :dynamic-temperature-exponent)
                                         (:dynatemp-exp . :dynamic-temperature-exponent)
                                         (:mirostat-lr . :mirostat-eta)
                                         (:mirostat-ent . :mirostat-tau)
                                         (:penalty-last-n . :repeat-last-n)
                                         (:penalty-repeat . :repeat-penalty)
                                         (:penalty-freq . :frequency-penalty)
                                         (:penalty-present . :presence-penalty))))
                            key)))
        (setq p (plist-put p canonical value))))
    (dolist (key '(:top-p :min-p :typical-p :temperature
                   :dynamic-temperature-range :dynamic-temperature-exponent
                   :repeat-penalty :frequency-penalty :presence-penalty
                   :top-n-sigma :xtc-probability :xtc-threshold
                   :adaptive-target :adaptive-decay :mirostat-tau :mirostat-eta
                   :dry-multiplier :dry-base))
      (setq p (plist-put p key (nl-llm-sampler--f32-round (plist-get p key)))))
    (setq p (plist-put p :logit-bias
                       (mapcar (lambda (bias)
                                 (cons (car bias)
                                       (nl-llm-sampler--f32-round (cdr bias))))
                               (plist-get p :logit-bias))))
    (setq p (plist-put p :adaptive-decay
                       (max 0.0 (min 0.99 (plist-get p :adaptive-decay)))))
    (when (> (plist-get p :dry-multiplier) 0.0)
      (setq p
            (plist-put
             p :dry-sequence-breakers
             (mapcar (lambda (breaker)
                       (if (stringp breaker)
                           (let ((tokenizer (plist-get p :dry-tokenizer)))
                             (unless (functionp tokenizer)
                               (error "Active DRY string breakers require :dry-tokenizer"))
                             (funcall tokenizer breaker))
                         breaker))
                     (plist-get p :dry-sequence-breakers)))))
    (let ((char-seq (plist-get p :sampling-seq))
          (seq (or (plist-get p :sampling-seq) (plist-get p :samplers))))
      (setq p (plist-put p :samplers (nl-llm-sampler--parse-seq seq (and char-seq t)))))
    (when (member "infill" (plist-get p :samplers))
      (unless (and (plist-get p :infill-eog-ids)
                   (functionp (plist-get p :infill-token-to-piece)))
        (error "Infill requires :infill-eog-ids and :infill-token-to-piece")))
    (let ((seed (plist-get p :seed)))
      (when (= seed #xffffffff)
        (setq seed (logand (truncate (* 1000000 (float-time))) #xffffffff)))
      (nl-llm-sampler--create :params p :history nil :history-tail nil
                              :history-reverse nil :history-length 0
                              :logit-bias-map
                              (nl-llm-sampler--make-bias-map (plist-get p :logit-bias))
                              :rng (nl-llm-sampler--mt-seed seed)
                              :xtc-rng (nl-llm-sampler--mt-seed seed)
                              :adaptive-rng (nl-llm-sampler--mt-seed seed)
                              :mirostat-rng (nl-llm-sampler--mt-seed seed)
                              :adaptive-weighted (nl-llm-sampler--f32-round
                                                  (/ (plist-get p :adaptive-target)
                                                     (nl-llm-sampler--f32-round
                                                      (- 1.0 (plist-get p :adaptive-decay)))))
                              :adaptive-total (nl-llm-sampler--f32-round
                                               (/ 1.0 (nl-llm-sampler--f32-round
                                                      (- 1.0 (plist-get p :adaptive-decay)))))
                              :adaptive-pending-id nil :adaptive-pending-index nil
                              :mirostat-mu (* 2.0 (plist-get p :mirostat-tau))
                              :reasoning-state 'idle
                              :reasoning-remaining (plist-get p :reasoning-budget-tokens)
                              :reasoning-force-pos 0))))

(defun nl-llm-sampler--logits (logits)
  "Decode LOGITS as vector or little-endian float32 unibyte string."
  (if (stringp logits)
      (let* ((n (/ (length logits) 4)) (v (make-vector n 0.0)) (i 0))
        (unless (= (* n 4) (length logits)) (error "Invalid f32 logit byte length"))
        (while (< i n)
          (let* ((bits (logior (aref logits (* i 4))
                               (ash (aref logits (+ 1 (* i 4))) 8)
                               (ash (aref logits (+ 2 (* i 4))) 16)
                               (ash (aref logits (+ 3 (* i 4))) 24))))
            (aset v i (nl-llm-sampler--f32 bits)))
          (setq i (1+ i)))
        v)
    (unless (vectorp logits) (signal 'wrong-type-argument (list 'vectorp logits)))
    (let* ((n (length logits)) (v (make-vector n 0.0)) (i 0))
      (while (< i n)
        (aset v i (nl-llm-sampler--f32-round (aref logits i)))
        (setq i (1+ i)))
      v)))

(defun nl-llm-sampler--candidate-input-p (input)
  "Return non-nil when INPUT is an (IDS . LOGITS) candidate pair."
  (and (consp input) (sequencep (car input))
       (or (vectorp (cdr input)) (stringp (cdr input)))))

(defun nl-llm-sampler--f32 (bits)
  "Convert IEEE-754 single precision BITS to an Elisp float."
  (let* ((sign (if (< (logand bits #x80000000) 1) 1.0 -1.0))
         (exponent (logand (ash bits -23) 255))
         (mantissa (logand bits #x7fffff)))
    (cond ((= exponent 255) (if (= mantissa 0) (* sign 1.0e+INF) 0.0))
          ((= exponent 0) (* sign mantissa (expt 2.0 -149)))
          (t (* sign (+ 1.0 (/ mantissa 8388608.0)) (expt 2.0 (- exponent 127)))))))

(defun nl-llm-sampler--f32-round (number)
  "Round NUMBER to IEEE-754 binary32 and return it as an Elisp float."
  (if (or (= number 0.0) (= number 1.0e+INF) (= number -1.0e+INF)
          (/= number number)) number
    (let* ((negative (< number 0.0)) (x (abs number))
           (parts (frexp x)) (fraction (car parts)) (exponent (cdr parts))
           (rounded (if (< exponent -125)
                        (ldexp (float (round (ldexp x 149))) -149)
                      (ldexp (float (round (ldexp fraction 24)))
                             (- exponent 24)))))
      (if (> exponent 128) (if negative -1.0e+INF 1.0e+INF)
        (if negative (- rounded) rounded)))))

(defun nl-llm-sampler--softmax-f32 (pairs)
  "Compute b13726 softmax probabilities with float32 intermediate rounding."
  (when pairs
    (let ((maximum (apply #'max (mapcar #'car pairs))) (sum 0.0) (weights nil))
      (dolist (x pairs)
        (let ((weight (nl-llm-sampler--f32-round (exp (nl-llm-sampler--f32-round (- (car x) maximum))))))
          (push (cons weight (cdr x)) weights)
          (setq sum (nl-llm-sampler--f32-round (+ sum weight)))))
      (setq weights (nreverse weights))
      (mapcar (lambda (x) (cons (nl-llm-sampler--f32-round (/ (car x) sum)) (cdr x))) weights))))

(defun nl-llm-sampler--dist-index (pairs state)
  "Sample PAIRS like b13726's dedicated dist sampler and advance STATE."
  (let* ((n (length pairs))
         (random (nl-llm-sampler--uniform-from-state state))
         (maximum (apply #'max (mapcar #'car pairs)))
         (weights (mapcar (lambda (pair)
                            (nl-llm-sampler--f32-round
                             (exp (nl-llm-sampler--f32-round
                                   (- (car pair) maximum)))))
                          pairs))
         (total (apply #'+ weights))
         (target (* total random))
         (sum 0.0) (index 0) (found nil) (rest weights))
    (while (and (< index n) (not found))
      (setq sum (+ sum (car rest))
            rest (cdr rest))
      (when (>= sum target) (setq found t))
      (unless found (setq index (1+ index))))
    (if found index (1- n))))

(defun nl-llm-sampler--discrete-index (weights state)
  "Draw from WEIGHTS with libstdc++ std::discrete_distribution and MT STATE."
  (if (<= (length weights) 1)
      0
    (let* ((random (nl-llm-sampler--uniform-from-state state))
           (total (apply #'+ (mapcar #'car weights)))
           (sum 0.0) (index 0))
      (while (and (< index (1- (length weights)))
                  (< (setq sum (+ sum (/ (car (nth index weights)) total))) random))
        (setq index (1+ index)))
      index)))

(defun nl-llm-sampler--better (a b)
  (or (> (car a) (car b)) (and (= (car a) (car b)) (< (cdr a) (cdr b)))))

(defun nl-llm-sampler--score-greater (a b)
  "The score-only comparator used by libstdc++ partial_sort."
  (> (car a) (car b)))

(defun nl-llm-sampler--heap-push (heap len top value)
  (let ((hole len))
    (while (and (> hole top)
                (nl-llm-sampler--score-greater (aref heap (/ (1- hole) 2)) value))
      (let ((parent (/ (1- hole) 2)))
        (aset heap hole (aref heap parent))
        (setq hole parent)))
    (aset heap hole value)))

(defun nl-llm-sampler--heap-adjust (heap hole len value)
  (let ((top hole) (second hole))
    (while (< hole (/ (1- len) 2))
      (setq second (* 2 (1+ hole)))
      (when (nl-llm-sampler--score-greater (aref heap second) (aref heap (1- second)))
        (setq second (1- second)))
      (aset heap hole (aref heap second))
      (setq hole second))
    (when (and (= (% len 2) 0) (= second (/ (- len 2) 2)))
      (setq second (* 2 (1+ hole)))
      (aset heap hole (aref heap (1- second)))
      (setq hole (1- second)))
    (nl-llm-sampler--heap-push heap hole top value)))

(defun nl-llm-sampler--std-partial-sort-heap (pairs count)
  "Emulate libstdc++ partial_sort of PAIRS to COUNT using score-only ties."
  (let* ((n (length pairs)) (k (min (max count 0) n))
         (values (vconcat pairs)) (i 0))
    (if (= k 0) nil
      ;; make_heap(first, middle, greater)
      (let ((parent (/ (- k 2) 2)))
        (while (>= parent 0)
          (nl-llm-sampler--heap-adjust values parent k (aref values parent))
          (setq parent (1- parent))))
      ;; heap_select(first, middle, last, greater)
      (setq i k)
      (while (< i n)
        (when (nl-llm-sampler--score-greater (aref values i) (aref values 0))
          (let ((value (aref values i)))
            (aset values i (aref values 0))
            (nl-llm-sampler--heap-adjust values 0 k value)))
        (setq i (1+ i)))
      ;; sort_heap(first, middle, greater)
      (let ((len k))
        (while (> len 1)
          (let ((root (aref values 0)) (value (aref values (1- len))))
            (aset values (1- len) root)
            (nl-llm-sampler--heap-adjust values 0 (1- len) value))
          (setq len (1- len))))
      (cl-subseq values 0 k))))

(defun nl-llm-sampler--partial-sort-bucket (pairs count)
  "Port llama.cpp b13726's 128-bucket partial sort for PAIRS."
  (let* ((buckets (make-vector 128 nil))
         (needed (min (max count 0) (length pairs)))
         (scale (nl-llm-sampler--f32-round 6.4)) (boundary 127) (have 0)
         (out nil) (i 0))
    (dolist (pair pairs)
      (let* ((value (car pair))
             (raw (cond ((= value -1.0e+INF) 0)
                        ((= value 1.0e+INF) 127)
                        ((/= value value) 0)
                        (t (truncate (nl-llm-sampler--f32-round
                                      (+ (nl-llm-sampler--f32-round (* scale value))
                                         64.0))))))
             (bucket (max 0 (min 127 raw))))
        (aset buckets bucket (cons pair (aref buckets bucket)))))
    (setq i 127)
    (while (and (>= i 0) (< have needed))
      (setq have (+ have (length (aref buckets i))))
      (when (>= have needed) (setq boundary i))
      (setq i (1- i)))
    (when (> needed 0)
      (setq have 0 i 127)
      (while (and (>= i boundary) (< have needed))
        (let* ((bucket (nreverse (aref buckets i)))
               (take (- needed have))
               (sorted (if (> i boundary)
                           (nl-llm-sampler--libstd-sort
                            (mapcar (lambda (x) (list (- (car x)) (cdr x) x)) bucket))
                         (append (nl-llm-sampler--std-partial-sort-heap bucket take)
                                 nil))))
          (setq out
                (nconc out (if (> i boundary)
                               (mapcar (lambda (x) (nth 2 x)) sorted)
                             sorted)))
          (setq have (+ have (length sorted))))
        (setq i (1- i))))
    out))

(defun nl-llm-sampler--std-partial-sort (pairs count)
  "Emulate b13726's bucketed partial sort of PAIRS to COUNT."
  (let ((needed (min (max count 0) (length pairs))))
    (if (<= needed 128)
        (nl-llm-sampler--std-partial-sort-heap pairs needed)
      (nl-llm-sampler--partial-sort-bucket pairs needed))))

(defun nl-llm-sampler--top-k (pairs k &optional sorted)
  "Return top K PAIRS in descending score order using a bounded heap."
  (if (<= k 0) pairs
    (if sorted (cl-subseq pairs 0 (min k (length pairs)))
      (append (nl-llm-sampler--std-partial-sort pairs k) nil))))

(defun nl-llm-sampler--vector-heap-adjust (ids scores hole len value)
  "Adjust the max heap in IDS against SCORES, placing VALUE at HOLE."
  (let ((top hole) (second hole))
    (while (< hole (/ (1- len) 2))
      (setq second (* 2 (1+ hole)))
      (when (> (aref scores (aref ids second))
               (aref scores (aref ids (1- second))))
        (setq second (1- second)))
      (aset ids hole (aref ids second))
      (setq hole second))
    (when (and (= (% len 2) 0) (= second (/ (- len 2) 2)))
      (setq second (* 2 (1+ hole)))
      (aset ids hole (aref ids (1- second)))
      (setq hole (1- second)))
    (while (and (> hole top)
                (> (aref scores (aref ids (/ (1- hole) 2)))
                   (aref scores value)))
      (aset ids hole (aref ids (/ (1- hole) 2)))
      (setq hole (/ (1- hole) 2)))
    (aset ids hole value)))

(defun nl-llm-sampler--vector-top-k (scores count)
  "Return exact b13726 top COUNT candidate pairs from vector SCORES."
  (let* ((n (length scores)) (k (min (max count 0) n))
         (ids (make-vector k 0)) (i 0))
    (if (= k 0) nil
      (progn
      (dotimes (j k) (aset ids j j))
      (let ((parent (/ (- k 2) 2)))
        (while (>= parent 0)
          (nl-llm-sampler--vector-heap-adjust ids scores parent k (aref ids parent))
          (setq parent (1- parent))))
      (setq i k)
      (while (< i n)
        (when (> (aref scores i) (aref scores (aref ids 0)))
          (nl-llm-sampler--vector-heap-adjust ids scores 0 k i))
        (setq i (1+ i)))
      (let ((len k))
        (while (> len 1)
          (let ((root (aref ids 0)) (value (aref ids (1- len))))
            (aset ids (1- len) root)
            (nl-llm-sampler--vector-heap-adjust ids scores 0 (1- len) value))
          (setq len (1- len))))
      (let ((out nil) (j 0))
        (while (< j k)
          (let ((id (aref ids j)))
            (push (cons (aref scores id) id) out))
          (setq j (1+ j)))
        (nreverse out))))))

(defun nl-llm-sampler--fast-top-k-prefix (sampler)
  "Return (INDEX . K) for top-k after vector-safe initial stages."
  (let* ((p (nl-llm-sampler-params sampler))
         (names (plist-get p :samplers)) (index 0) (found nil))
    (when (and (null (plist-get p :ignore-eos))
               (null (plist-get p :grammar-mask)))
      (while (and names (not found))
        (let ((name (car names)))
          (cond
           ((string= name "top-k")
            (when (and (> (plist-get p :top-k) 0) (<= (plist-get p :top-k) 128))
              (setq found (cons index (plist-get p :top-k))))
            (setq names nil))
           ((or (string= name "penalties") (string= name "dry")
                (string= name "top-n-sigma"))
            (setq index (1+ index) names (cdr names)))
           (t (setq names nil)))))
    found)))

(defun nl-llm-sampler--vector-prefix (sampler values counts prefix)
  "Apply vector-safe PREFIX stages and biases to VALUES using COUNTS."
  (let* ((p (nl-llm-sampler-params sampler))
         (n (length values)) (biases (nl-llm-sampler-logit-bias-map sampler)))
    (maphash (lambda (id bias)
               (when (and (integerp id) (<= 0 id) (< id n))
                 (aset values id (+ (aref values id) bias))))
             biases)
    (dolist (name prefix)
      (cond
       ((string= name "penalties")
        (let ((last-n (plist-get p :repeat-last-n))
              (repeat (plist-get p :repeat-penalty))
              (frequency (plist-get p :frequency-penalty))
              (presence (plist-get p :presence-penalty)))
          (unless (or (= last-n 0)
                      (and (= repeat 1.0) (= frequency 0.0) (= presence 0.0)))
            (maphash
             (lambda (id count)
               (when (and (> count 0) (integerp id) (<= 0 id) (< id n))
                 (let ((score (aref values id)))
                   (setq score
                         (nl-llm-sampler--f32-round
                          (if (> score 0.0) (/ score repeat) (* score repeat))))
                   (let* ((freq-term (nl-llm-sampler--f32-round (* (float count) frequency)))
                          (presence-term (nl-llm-sampler--f32-round presence))
                          (penalty (nl-llm-sampler--f32-round (+ freq-term presence-term))))
                     (aset values id (nl-llm-sampler--f32-round (- score penalty)))))))
             counts))))
       ((string= name "dry")
        (when (and (> (plist-get p :dry-multiplier) 0.0)
                   (>= (plist-get p :dry-base) 1.0)
                   (> (plist-get p :dry-penalty-last-n) 0))
          (let ((sparse nil) (seen (make-hash-table :test 'eql))
                (recent (nl-llm-sampler-history-reverse sampler))
                (remaining (min (plist-get p :dry-penalty-last-n)
                                (nl-llm-sampler-history-length sampler))))
            (while (> remaining 0)
              (let ((id (car recent)))
                (when (and (integerp id) (<= 0 id) (< id n)
                           (not (gethash id seen)))
                  (puthash id t seen)
                  (push (cons (aref values id) id) sparse)))
              (setq recent (cdr recent) remaining (1- remaining)))
            (let ((filtered (car (nl-llm-sampler--dry-filter sampler sparse))))
              (dolist (pair filtered) (aset values (cdr pair) (car pair)))))))
       ((string= name "top-n-sigma")
        (let ((sigma (plist-get p :top-n-sigma)))
          (when (> sigma 0.0)
            (let ((maximum -1.0e+INF) (sum 0.0) (count 0)
                  (variance-sum 0.0) (mean 0.0) (std 0.0) (cut 0.0))
              (dotimes (id n)
                (let ((score (aref values id)))
                  (unless (= score -1.0e+INF)
                    (setq maximum (max maximum score)
                          sum (nl-llm-sampler--f32-round (+ sum score))
                          count (1+ count)))))
              (when (> count 0)
                (setq mean (nl-llm-sampler--f32-round (/ sum count)))
                (dotimes (id n)
                  (let ((score (aref values id)))
                    (unless (= score -1.0e+INF)
                      (let ((delta (nl-llm-sampler--f32-round (- score mean))))
                        (setq variance-sum
                              (nl-llm-sampler--f32-round
                               (+ variance-sum
                                  (nl-llm-sampler--f32-round (* delta delta)))))))))
                (setq std (nl-llm-sampler--f32-round
                           (sqrt (nl-llm-sampler--f32-round (/ variance-sum count)))))
                (setq cut (nl-llm-sampler--f32-round
                           (- maximum (nl-llm-sampler--f32-round (* sigma std)))))
                (dotimes (id n)
                  (when (< (aref values id) cut) (aset values id -1.0e+INF))))))))))))

(defun nl-llm-sampler--dry-filter (sampler pairs)
  "Apply b13726 DRY penalties to PAIRS using SAMPLER's accepted token history."
  (let* ((p (nl-llm-sampler-params sampler))
         (multiplier (plist-get p :dry-multiplier))
         (base (plist-get p :dry-base))
         (allowed (plist-get p :dry-allowed-length))
         (limit (plist-get p :dry-penalty-last-n))
         (recent (nl-llm-sampler-history-reverse sampler))
         (recent-count (min (max limit 0) (nl-llm-sampler-history-length sampler)))
         (tokens (let ((out nil) (i 0))
                   (while (< i recent-count)
                     (push (car recent) out)
                     (setq recent (cdr recent) i (1+ i)))
                   out))
         (breakers (plist-get p :dry-sequence-breakers))
         (n (length tokens)))
    (if (or (= multiplier 0.0) (< base 1.0) (<= limit 0)
            (<= n allowed)) (list pairs nil)
        (let* ((rev (vconcat (reverse tokens)))
             (z (make-vector n 0)) (left 0) (right 0)
             (repeat-by-id (make-hash-table :test 'eql))
             (rep-limit n) (i 1))
        ;; Port the reference's reverse Z algorithm branch for branch.
        (while (< i n)
          (if (> i right)
              (let ((count 0))
                (while (and (< (+ count i) n)
                            (eql (aref rev count) (aref rev (+ count i))))
                  (setq count (1+ count)))
                (aset z i (min count rep-limit))
                (when (> count 0)
                  (setq left i right (+ i count -1))))
            (let* ((p (- i left))
                   (right-part-len (+ (- right i) 1))
                   (prior (aref z p))
                   (count 0))
              (if (< prior right-part-len)
                  (setq count (min prior rep-limit))
                (setq count (1+ right))
                (while (and (< count n)
                            (eql (aref rev count) (aref rev (- count i))))
                  (setq count (1+ count)))
                (setq right (1- count)
                      count (min (- count i) rep-limit)
                      left i))
              (aset z i count)))
          (setq i (1+ i)))
        ;; Stop the usable suffix at the most recent sequence breaker.
        (setq i 0)
        (let ((found nil))
          (while (and (< i n) (not found))
            (let ((head (aref rev i)) (longest -1))
              (dolist (breaker breakers)
                (when (and breaker (eql (car breaker) head)
                           (<= (1- (length breaker)) i))
                  (let ((offset 1) (matches t))
                    (while (and matches (< offset (length breaker)))
                      (unless (eql (nth offset breaker) (aref rev (- i offset)))
                        (setq matches nil))
                      (setq offset (1+ offset)))
                    (when matches (setq longest (max longest (1- (length breaker)))))))
              (when (>= longest 0)
                (setq rep-limit (- i longest) found t)))
            (setq i (1+ i)))))
        ;; A token after a repeated suffix is penalized by that suffix's length.
        (setq i 0)
        (while (< i (1- (length tokens)))
          (let ((repeat (min rep-limit (aref z (- (length tokens) 1 i)))))
            (when (>= repeat allowed)
              (let* ((id (nth (1+ i) tokens))
                     (previous (gethash id repeat-by-id 'missing)))
                (when (or (eq previous 'missing) (> repeat previous))
                  (puthash id repeat repeat-by-id)))))
          (setq i (1+ i)))
        (list
         (mapcar (lambda (pair)
                   (let ((repeat (gethash (cdr pair) repeat-by-id)))
                     (if (and repeat (>= repeat allowed)
                              (not (cl-some (lambda (breaker)
                                              (and (= (length breaker) 1)
                                                   (eql (car breaker) (cdr pair))))
                                            breakers)))
                         (let* ((exponent
                                 (min (- repeat allowed)
                                      (if (> base 1.000001)
                                          (floor (/ 88.7228391 (log base)))
                                        (- repeat allowed))))
                                (power (nl-llm-sampler--f32-round (expt base exponent)))
                                (penalty (nl-llm-sampler--f32-round (* multiplier power))))
                           (cons (nl-llm-sampler--f32-round (- (car pair) penalty))
                                 (cdr pair)))
                       pair)))
                 pairs)
         (>= rep-limit allowed))))))

(defun nl-llm-sampler--infill-filter (sampler pairs)
  "Apply the b13726 infill candidate policy to PAIRS."
  (let* ((p (nl-llm-sampler-params sampler))
         (ordered (append (nl-llm-sampler--std-partial-sort pairs (length pairs)) nil))
         (initial (nl-llm-sampler--softmax-f32 ordered))
         (n (length ordered)) (txt 0.0) (eog 0.0))
    (dolist (candidate initial)
      (if (memq (cdr candidate) (plist-get p :infill-eog-ids))
          (setq eog (nl-llm-sampler--f32-round (+ eog (car candidate))))
        (setq txt (nl-llm-sampler--f32-round (+ txt (car candidate))))))
    (if (> (* 3.0 eog n) txt)
        (let* ((kept (cl-remove-if-not
                      (lambda (candidate)
                        (memq (cdr candidate) (plist-get p :infill-eog-ids)))
                      initial))
               (sum (nl-llm-sampler--sum-f32 (mapcar #'car kept))))
          (mapcar (lambda (candidate)
                    (cons (log (/ (car candidate) sum)) (cdr candidate))) kept))
      (let ((weights (vconcat (mapcar #'car initial)))
            (ids (vconcat (mapcar #'cdr initial)))
            (active (make-vector n t))
            (to-piece (plist-get p :infill-token-to-piece))
            (pieces (make-vector n nil))
            (groups (make-hash-table :test 'eql))
            (trie (make-hash-table :test 'eql))
            (order (number-sequence 0 (1- n))))
        ;; Process shorter pieces first. A trie assigns every token to its
        ;; shortest candidate-prefix ancestor in O(total piece length).
        (dotimes (i n) (aset pieces i (funcall to-piece (aref ids i))))
        (setq order (sort order
                          (lambda (a b)
                            (< (length (or (aref pieces a) ""))
                               (length (or (aref pieces b) ""))))))
        (dolist (i order)
          (let ((piece (aref pieces i)) (node trie) (component nil))
            (if (or (not (stringp piece)) (= (length piece) 0))
                (setq component i)
              (dotimes (pos (length piece))
                (let* ((char (aref piece pos)) (child (gethash char node)))
                  (unless child
                    (setq child (make-hash-table :test 'eql))
                    (puthash char child node))
                  (setq node child)
                  (when (gethash :component node)
                    (setq component (gethash :component node)))))
              (unless component
                (setq component (or (gethash :component node) i))
                (puthash :component component node)))
            (puthash component (cons i (gethash component groups)) groups)))
        (maphash
         (lambda (_component members)
           (setq members (sort members #'<))
           (let ((dst (car members)) (sum 0.0))
             (dolist (i members)
               (when (> (aref weights i) (aref weights dst)) (setq dst i))
               (setq sum (nl-llm-sampler--f32-round (+ sum (aref weights i)))))
             (aset weights dst sum)
             (dolist (i members)
               (unless (= i dst) (aset active i nil)))))
         groups)
        (let ((kept nil) (n-non-eog 0) (sum 0.0))
          (dotimes (i n)
            (when (aref active i)
              (let ((is-eog (memq (aref ids i) (plist-get p :infill-eog-ids))))
                (when (or is-eog (>= (aref weights i) 0.2))
                  (unless is-eog (setq n-non-eog (1+ n-non-eog)))
                  (push (cons (aref weights i) (aref ids i)) kept)
                  (setq sum (nl-llm-sampler--f32-round (+ sum (aref weights i))))))))
          (setq kept (nreverse kept))
          (if (= n-non-eog 0)
              (let ((eot (or (plist-get p :infill-eot-id) (plist-get p :eos-id))))
                (unless eot (error "Infill needs :infill-eot-id when no text survives"))
                (list (cons 0.0 eot)))
            (progn
              (setq kept (mapcar (lambda (candidate)
                                   (cons (nl-llm-sampler--f32-round
                                          (/ (car candidate) sum)) (cdr candidate)))
                                 kept))
              (let ((threshold (/ 1.0 (1+ n-non-eog))))
                (setq kept
                      (cl-remove-if-not
                       (lambda (candidate)
                         (or (memq (cdr candidate) (plist-get p :infill-eog-ids))
                             (>= (car candidate) threshold)))
                       kept)))
              (setq sum (nl-llm-sampler--sum-f32 (mapcar #'car kept)))
              (mapcar (lambda (candidate)
                        (cons (log (/ (car candidate) sum)) (cdr candidate))) kept))))))))

(defun nl-llm-sampler--probabilities (pairs)
  "Return b13726 float32 softmax probabilities for PAIRS."
  (nl-llm-sampler--softmax-f32 pairs))

(defun nl-llm-sampler--sum-f32 (values)
  "Sum VALUES with b13726 float32 accumulation."
  (let ((sum 0.0))
    (dolist (value values sum)
      (setq sum (nl-llm-sampler--f32-round (+ sum value))))))

(defun nl-llm-sampler--mt-seed (seed)
  "Create the 624-word MT19937 state initialized from integer SEED."
  (when (= seed #xffffffff) (setq seed (logand (truncate (* 1000000 (float-time))) #xffffffff)))
  (let ((state (make-vector 625 0)) (i 1))
    (aset state 0 (logand seed #xffffffff))
    (while (< i 624)
      (let ((prev (aref state (1- i))))
        (aset state i (logand #xffffffff
                              (+ (* 1812433253 (logxor prev (ash prev -30))) i))))
      (setq i (1+ i)))
    (aset state 624 624)
    state))

(defun nl-llm-sampler--mt-next-state (state)
  "Advance MT19937 STATE and return one unsigned 32-bit result."
  (let ((index (aref state 624)))
    (when (>= index 624)
      (dotimes (i 624)
        (let* ((y (logior (logand (aref state i) #x80000000)
                          (logand (aref state (mod (1+ i) 624)) #x7fffffff)))
               (v (logxor (aref state (mod (+ i 397) 624)) (ash y -1))))
          (when (= (logand y 1) 1) (setq v (logxor v #x9908b0df)))
          (aset state i (logand v #xffffffff))))
      (setq index 0))
    (let ((y (aref state index)))
      (setq y (logxor y (ash y -11)))
      (setq y (logxor y (logand (ash y 7) #x9d2c5680)))
      (setq y (logxor y (logand (ash y 15) #xefc60000)))
      (setq y (logxor y (ash y -18)))
      (aset state 624 (1+ index))
      y)))

(defun nl-llm-sampler--mt-next (sampler)
  "Advance SAMPLER's distribution generator and return one uint32."
  (nl-llm-sampler--mt-next-state (nl-llm-sampler-rng sampler)))

(defun nl-llm-sampler--uniform (sampler)
  "Advance SAMPLER's mt19937 and return libstdc++ canonical double."
  (nl-llm-sampler--uniform-from-state (nl-llm-sampler-rng sampler)))

(defun nl-llm-sampler--uniform-from-state (state)
  "Advance MT state STATE and return libstdc++ canonical double."
  (let ((first (nl-llm-sampler--mt-next-state state))
        (second (nl-llm-sampler--mt-next-state state)))
    (/ (+ first (* second 4294967296.0)) 18446744073709551616.0)))

(defun nl-llm-sampler--uniform-float (state)
  "Return the libstdc++ uniform_real_distribution<float> value from STATE."
  (nl-llm-sampler--f32-round
   (/ (nl-llm-sampler--f32-round
       (float (nl-llm-sampler--mt-next-state state)))
      4294967296.0)))

(defun nl-llm-sampler--filter-p (pairs cutoff min-keep &optional sorted)
  (let* ((n (length pairs))
         (probabilities (nl-llm-sampler--probabilities pairs))
         (prob-by-id (make-hash-table :test 'eql))
         (ordered (cond (sorted pairs)
                        ((> n 1024)
                         (append (nl-llm-sampler--std-partial-sort pairs 256) nil))
                        (t (append (nl-llm-sampler--std-partial-sort pairs n) nil))))
         (cum 0.0) (out nil) (done nil) (kept 0) (index 0) (full nil))
    (dolist (prob probabilities) (puthash (cdr prob) (car prob) prob-by-id))
    (while (and ordered (not done))
      (let* ((candidate (car ordered))
             (prob (gethash (cdr candidate) prob-by-id 0.0)))
        (push candidate out)
        (setq cum (nl-llm-sampler--f32-round (+ cum prob))
              kept (1+ kept)
              index (1+ index))
        (when (and (>= cum cutoff) (>= kept min-keep)) (setq done t)))
      (if (and (> n 1024) (not sorted) (= index 256) (not done))
          (progn
            (setq full (append (nl-llm-sampler--std-partial-sort pairs n) nil)
                  ordered (nthcdr 256 full)
                  out (reverse (cl-subseq full 0 256))))
        (setq ordered (cdr ordered))))
    (nreverse out)))

(defun nl-llm-sampler--typical-swap (v a b)
  (let ((x (aref v a))) (aset v a (aref v b)) (aset v b x)))

(defun nl-llm-sampler--typical-partition (v lo hi)
  (let ((first (1+ lo)) (last hi) (pivot lo) done)
    (while (not done)
      (while (< (car (aref v first)) (car (aref v pivot)))
        (setq first (1+ first)))
      (setq last (1- last))
      (while (< (car (aref v pivot)) (car (aref v last)))
        (setq last (1- last)))
      (if (< first last)
          (progn
            (nl-llm-sampler--typical-swap v first last)
            (setq first (1+ first)))
        (setq done t)))
    first))

(defun nl-llm-sampler--typical-intro (v lo hi depth)
  (while (> (- hi lo) 16)
    (if (= depth 0)
        (let* ((count (- hi lo))
               (sorted (nl-llm-sampler--std-partial-sort-heap
                        (mapcar (lambda (item) (cons (- (car item)) item))
                                (cl-subseq v lo hi)) count)))
          (dotimes (i count) (aset v (+ lo i) (cdr (aref sorted i))))
          (setq hi lo))
      (setq depth (1- depth))
      (let* ((mid (+ lo (/ (- hi lo) 2)))
             (a (1+ lo)) (c (1- hi)) (result lo))
        ;; libstdc++ __move_median_to_first, with the typical score comparator.
        (cond ((< (car (aref v a)) (car (aref v mid)))
               (cond ((< (car (aref v mid)) (car (aref v c)))
                      (nl-llm-sampler--typical-swap v result mid))
                     ((< (car (aref v a)) (car (aref v c)))
                      (nl-llm-sampler--typical-swap v result c))
                     (t (nl-llm-sampler--typical-swap v result a))))
              ((< (car (aref v a)) (car (aref v c)))
               (nl-llm-sampler--typical-swap v result a))
              ((< (car (aref v mid)) (car (aref v c)))
               (nl-llm-sampler--typical-swap v result c))
              (t (nl-llm-sampler--typical-swap v result mid)))
        (let ((cut (nl-llm-sampler--typical-partition v lo hi)))
          (nl-llm-sampler--typical-intro v cut hi depth)
          (setq hi cut)))))
  v)

(defun nl-llm-sampler--libstd-sort (items)
  "Sort ITEMS with the score-only tie behavior of libstdc++."
  (let* ((v (vconcat items)) (n (length items)) (i 1))
    (when (> n 1)
      (nl-llm-sampler--typical-intro v 0 n (* 2 (floor (log n 2))))
      (while (< i n)
        (let ((item (aref v i)) (j i))
          (if (< (car item) (car (aref v 0)))
              (progn
                (while (> j 0)
                  (aset v j (aref v (1- j))) (setq j (1- j)))
                (aset v 0 item))
            (while (and (> j 0) (< (car item) (car (aref v (1- j)))))
              (aset v j (aref v (1- j))) (setq j (1- j)))
            (aset v j item)))
        (setq i (1+ i))))
    (append v nil)))

(defun nl-llm-sampler--typical (pairs cutoff min-keep &optional sorted)
  "Apply llama.cpp typical sampling to PAIRS and return retained pairs."
  (if (or (>= cutoff 1.0) (null pairs)) pairs
    (let* ((pairs (if sorted pairs
                    (append (nl-llm-sampler--std-partial-sort pairs (length pairs)) nil)))
           (probabilities (nl-llm-sampler--probabilities pairs))
           (entropy 0.0) (ranked nil) (index 0) (cumulative 0.0) (result nil) (done nil))
      (dolist (x probabilities)
        (setq entropy
              (nl-llm-sampler--f32-round
               (+ entropy
                  (nl-llm-sampler--f32-round
                   (* (- (car x))
                      (nl-llm-sampler--f32-round (log (car x)))))))))
      (dolist (x probabilities)
        (let* ((prob (car x))
               (score (nl-llm-sampler--f32-round
                       (abs (nl-llm-sampler--f32-round
                             (- (nl-llm-sampler--f32-round (- (log prob))) entropy))))))
          (push (list score index x (nth index pairs)) ranked))
        (setq index (1+ index)))
      (setq ranked (nl-llm-sampler--libstd-sort (nreverse ranked)))
      (dolist (entry ranked)
        (unless done
          (let ((probability (nth 2 entry)) (x (nth 3 entry)))
            (push x result)
            (setq cumulative
                  (nl-llm-sampler--f32-round (+ cumulative (car probability)))))
          (when (and (> cumulative (nl-llm-sampler--f32-round cutoff))
                     (>= (length result) min-keep))
            (setq done t))))
      (nreverse result))))

(defun nl-llm-sampler--min-p-filter (pairs probability min-keep sorted)
  "Apply b13726 MIN-P to PAIRS, preserving input order on its fast path."
  (if (null pairs) (list nil sorted)
    (let* ((log-p (nl-llm-sampler--f32-round (log probability)))
           (maximum -3.402823466e+38)
           (_ (dolist (x pairs)
                (when (> (car x) maximum) (setq maximum (car x)))))
           (threshold (nl-llm-sampler--f32-round (+ maximum log-p)))
           (filtered (unless sorted
                       (cl-remove-if (lambda (x) (< (car x) threshold)) pairs))))
      (if (and filtered (>= (length filtered) min-keep))
          (list filtered sorted)
        (let* ((ordered (if sorted pairs
                          (append (nl-llm-sampler--std-partial-sort
                                   pairs (length pairs)) nil)))
               (cut (nl-llm-sampler--f32-round (+ (caar ordered) log-p)))
               (rest (cdr ordered)) (index 1) (out (list (car ordered))))
          (while (and rest
                      (or (< index min-keep) (>= (caar rest) cut)))
            (push (car rest) out)
            (setq rest (cdr rest) index (1+ index)))
          (list (nreverse out) t))))))

(defun nl-llm-sampler--prepare (sampler logits)
  (let* ((p (nl-llm-sampler-params sampler))
         (candidate-p (nl-llm-sampler--candidate-input-p logits))
         (candidate-ids (and candidate-p (car logits)))
         (v (nl-llm-sampler--logits (if candidate-p (cdr logits) logits)))
         (n (length v)) (hist (nl-llm-sampler-history-reverse sampler))
         (hist-count (nl-llm-sampler-history-length sampler))
         (lastn (plist-get p :repeat-last-n)) (counts (make-hash-table :test 'eql))
         (samplers (plist-get p :samplers))
         (candidate-top-k (and candidate-p (string= (or (car samplers) "") "top-k")
                               (plist-get p :top-k)))
         (fast (and (not candidate-p) (nl-llm-sampler--fast-top-k-prefix sampler)))
         (pairs nil) (sorted nil) (i 0) (remaining (min (max lastn 0) hist-count)))
    (when candidate-p
      (unless (and (vectorp candidate-ids) (plist-get p :n-vocab)
                   (> (plist-get p :n-vocab) 0) candidate-top-k (> candidate-top-k 0)
                   (= (length candidate-ids) n)
                   (= n (min candidate-top-k (plist-get p :n-vocab)))
                   (null (plist-get p :ignore-eos)) (null (plist-get p :grammar-mask)))
        (error "Candidate logits require :n-vocab and an exact first top-k candidate set")))
    (while (> remaining 0)
      (let ((id (car hist)))
        (puthash id (1+ (gethash id counts 0)) counts))
      (setq hist (cdr hist) remaining (1- remaining)))
    (when fast
      (nl-llm-sampler--vector-prefix
       sampler v counts (cl-subseq (plist-get p :samplers) 0 (car fast)))
      (setq pairs (nl-llm-sampler--vector-top-k v (cdr fast)) sorted t))
    (when candidate-p
      (setq i 0)
      (while (< i n)
        (let* ((id (aref candidate-ids i))
               (bias (gethash id (nl-llm-sampler-logit-bias-map sampler))))
          (unless (and (integerp id) (<= 0 id) (< id (plist-get p :n-vocab)))
            (error "Candidate token id outside :n-vocab"))
          (push (cons (if bias (+ (aref v i) bias) (aref v i)) id) pairs))
        (setq i (1+ i)))
      (setq pairs (nreverse pairs) sorted t))
    (unless (or fast candidate-p)
      (while (< i n)
        (let ((x (aref v i)))
          (when (and (not (and (plist-get p :ignore-eos) (eql i (plist-get p :eos-id))))
                     (or (null (plist-get p :grammar-mask))
                         (funcall (plist-get p :grammar-mask) i)))
            (let ((bias (gethash i (nl-llm-sampler-logit-bias-map sampler))))
              (when bias (setq x (+ x bias)))
              (push (cons x i) pairs))))
        (setq i (1+ i)))
      (setq pairs (nreverse pairs)))
    (dolist (name (nthcdr (cond (fast (1+ (car fast))) (candidate-p 1) (t 0)) samplers))
      (cond
       ((string= name "penalties")
        (let ((last-n (plist-get p :repeat-last-n))
              (repeat (plist-get p :repeat-penalty))
              (frequency (plist-get p :frequency-penalty))
              (presence (plist-get p :presence-penalty)))
          (unless (or (= last-n 0)
                      (and (= repeat 1.0) (= frequency 0.0) (= presence 0.0)))
            (setq pairs
                  (mapcar (lambda (pair)
                            (let* ((id (cdr pair)) (count (gethash id counts 0))
                                   (score (car pair)))
                              (when (> count 0)
                                (setq score
                                      (nl-llm-sampler--f32-round
                                       (if (> score 0.0)
                                           (/ score repeat)
                                         (* score repeat))))
                                (let* ((freq-term
                                        (nl-llm-sampler--f32-round
                                         (* (float count) frequency)))
                                       (presence-term
                                        (nl-llm-sampler--f32-round (* 1.0 presence)))
                                       (penalty (nl-llm-sampler--f32-round
                                                 (+ freq-term presence-term))))
                                  (setq score (nl-llm-sampler--f32-round
                                               (- score penalty)))))
                              (cons score id)))
                          pairs)
                  sorted nil))))
       ((string= name "greedy")
        (setq pairs (nl-llm-sampler--top-k pairs 1 sorted) sorted t))
       ((string= name "dry")
        (let ((result (nl-llm-sampler--dry-filter sampler pairs)))
          (setq pairs (car result))
          (when (cadr result) (setq sorted nil))))
       ((string= name "infill")
        (setq pairs (nl-llm-sampler--infill-filter sampler pairs)))
       ((string= name "top-k")
        (let ((k (plist-get p :top-k)))
          (when (> k 0) (setq pairs (nl-llm-sampler--top-k pairs k sorted) sorted t))))
       ((string= name "top-p")
        (when (< (plist-get p :top-p) 1.0)
          (setq pairs (nl-llm-sampler--filter-p pairs (plist-get p :top-p)
                                                (plist-get p :min-keep) sorted)
                sorted t)))
       ((string= name "min-p")
        (when (> (plist-get p :min-p) 0)
          (let ((result (nl-llm-sampler--min-p-filter
                         pairs (plist-get p :min-p) (plist-get p :min-keep) sorted)))
            (setq pairs (car result) sorted (cadr result)))))
       ((string= name "top-n-sigma")
        (let ((n-sigma (plist-get p :top-n-sigma)))
          (when (and (> n-sigma 0.0) (> (length pairs) 1))
            (let* ((finite (cl-remove-if (lambda (x) (= (car x) -1.0e+INF)) pairs))
                   (count (length finite))
                   (maximum (if pairs (caar pairs) -1.0e+INF))
                   (sum 0.0) (variance-sum 0.0))
              (dolist (x finite)
                (setq maximum (max maximum (car x))
                      sum (nl-llm-sampler--f32-round (+ sum (car x)))))
              (let* ((mean (if (> count 0)
                               (nl-llm-sampler--f32-round (/ sum count)) 0.0))
                     (std 0.0))
                (dolist (x finite)
                  (let ((delta (nl-llm-sampler--f32-round (- (car x) mean))))
                    (setq variance-sum
                          (nl-llm-sampler--f32-round
                           (+ variance-sum
                              (nl-llm-sampler--f32-round (* delta delta)))))))
                (when (> count 0)
                  (setq std (nl-llm-sampler--f32-round
                             (sqrt (nl-llm-sampler--f32-round (/ variance-sum count))))))
                (let ((cut (nl-llm-sampler--f32-round
                            (- maximum (nl-llm-sampler--f32-round (* n-sigma std))))))
                  (setq pairs
                        (mapcar (lambda (x)
                                  (cons (if (< (car x) cut) -1.0e+INF (car x)) (cdr x)))
                                pairs))))))))
       ((string= name "xtc")
        (let ((chance-p (plist-get p :xtc-probability))
              (threshold (plist-get p :xtc-threshold))
              (min-keep (plist-get p :min-keep)))
          (when (and (> chance-p 0.0) (<= threshold 0.5) (> (length pairs) 1)
                     (<= (nl-llm-sampler--uniform-float (nl-llm-sampler-xtc-rng sampler)) chance-p))
            (unless sorted
              (setq pairs (append (nl-llm-sampler--std-partial-sort pairs (length pairs)) nil)
                    sorted t))
            (let ((position 0) (index 0) (probabilities (nl-llm-sampler--probabilities pairs)))
              (while (and probabilities (>= (caar probabilities) threshold))
                (setq position index probabilities (cdr probabilities) index (1+ index)))
              (when (and (> position 0) (>= (- (length pairs) position) min-keep))
                (setq pairs (nthcdr position pairs)))))))
       ((string= name "typical")
        (when (< (plist-get p :typical-p) 1.0)
          (setq pairs (nl-llm-sampler--typical pairs (plist-get p :typical-p)
                                               (plist-get p :min-keep) sorted)
                sorted nil)))
       ((or (string= name "temp") (string= name "temp-ext"))
        (let* ((temp (plist-get p :temperature))
               (delta (plist-get p :dynamic-temperature-range))
               (exponent (plist-get p :dynamic-temperature-exponent)))
          (when (and (> delta 0.0) (> (length pairs) 1))
            (unless sorted
              (setq pairs (append (nl-llm-sampler--std-partial-sort pairs (length pairs)) nil)
                    sorted t))
            (let* ((ps (nl-llm-sampler--probabilities pairs)) (entropy 0.0)
                   (min-temp (nl-llm-sampler--f32-round (max 0.0 (- temp delta))))
                   (max-temp (nl-llm-sampler--f32-round (+ temp delta)))
                   (max-entropy (nl-llm-sampler--f32-round
                                 (- (log (nl-llm-sampler--f32-round
                                          (/ 1.0 (float (length pairs)))))))))
              (dolist (x ps)
                (when (> (car x) 0.0)
                  (setq entropy (nl-llm-sampler--f32-round
                                 (+ entropy
                                    (nl-llm-sampler--f32-round
                                     (* (- (car x))
                                        (nl-llm-sampler--f32-round (log (car x))))))))))
              (let* ((normalized (nl-llm-sampler--f32-round (/ entropy max-entropy)))
                     (power (nl-llm-sampler--f32-round
                             (expt normalized (nl-llm-sampler--f32-round exponent))))
                     (span (nl-llm-sampler--f32-round (- max-temp min-temp))))
                (setq temp (nl-llm-sampler--f32-round
                            (+ min-temp (nl-llm-sampler--f32-round (* span power))))))))
          (unless (and (> delta 0.0) (<= (length pairs) 1))
            (cond ((<= temp 0)
                 (let ((best (car pairs)) (rest (cdr pairs)))
                   (dolist (x rest)
                     (when (> (car x) (car best)) (setq best x)))
                   (setq pairs (mapcar (lambda (x)
                                         (cons (if (= (cdr x) (cdr best)) (car best) -1.0e+INF)
                                               (cdr x))) pairs))))
                ((/= temp 1.0)
                 (setq pairs (mapcar (lambda (x)
                                       (cons (nl-llm-sampler--f32-round (/ (car x) temp))
                                             (cdr x))) pairs)))))))
       ((string= name "dist") nil)
       (t nil)))
    pairs))

;;;###autoload
(defun nl-llm-sampler-probs (sampler logits n)
  "Return up to N (TOKEN . PROBABILITY) candidates for SAMPLER and LOGITS."
  (let ((forced (and (eq (nl-llm-sampler-reasoning-state sampler) 'forcing)
                     (nth (nl-llm-sampler-reasoning-force-pos sampler)
                          (plist-get (nl-llm-sampler-params sampler)
                                     :reasoning-budget-forced)))))
    (if forced
        (if (> n 0) (list (cons forced 1.0)) nil)
      (let ((ps (nl-llm-sampler--probabilities (nl-llm-sampler--prepare sampler logits))))
        (setq ps (sort ps (lambda (a b) (> (car a) (car b)))))
        (setq ps (cl-subseq ps 0 (min (max n 0) (length ps))))
        (let ((total (apply #'+ (mapcar #'car ps))))
          (if (> total 0.0)
              (mapcar (lambda (x) (cons (/ (car x) total) (cdr x))) ps)
            ps))))))

;;;###autoload
(defun nl-llm-sampler-sample (sampler logits)
  "Sample one token id from SAMPLER and LOGITS."
  (let* ((params (nl-llm-sampler-params sampler))
         (mirostat (plist-get params :mirostat))
         (pairs (unless (> mirostat 0) (nl-llm-sampler--prepare sampler logits)))
         (adaptive (member "adaptive-p" (plist-get (nl-llm-sampler-params sampler) :samplers)))
         (forced (and (eq (nl-llm-sampler-reasoning-state sampler) 'forcing)
                      (nth (nl-llm-sampler-reasoning-force-pos sampler)
                           (plist-get params :reasoning-budget-forced))))
         (id (if forced forced
               (if (> mirostat 0)
                 (nl-llm-sampler--mirostat-sample sampler logits)
               (if adaptive
                 (nl-llm-sampler--adaptive-sample sampler pairs)
               (if (null (member "dist"
                                 (plist-get (nl-llm-sampler-params sampler) :samplers)))
                 (cdr (car (nl-llm-sampler--top-k pairs 1)))
               (let ((index (nl-llm-sampler--dist-index
                             pairs (nl-llm-sampler-rng sampler))))
                 (cdr (nth index pairs)))))))))
    (unless id (error "Sampler has no allowed candidates"))
    id))

(defun nl-llm-sampler--adaptive-sample (sampler pairs)
  "Select from PAIRS with SAMPLER's adaptive-p state and remember pending ID."
  (let* ((p (nl-llm-sampler-params sampler))
         (target (plist-get p :adaptive-target))
         (original (nl-llm-sampler--probabilities pairs))
         (adapted (if (< target 0.0) target
                    (nl-llm-sampler--f32-round
                     (max 0.0 (min 1.0
                                  (nl-llm-sampler--f32-round
                                   (- (nl-llm-sampler--f32-round (* 2.0 target))
                                      (nl-llm-sampler--f32-round
                                       (/ (nl-llm-sampler-adaptive-weighted sampler)
                                          (nl-llm-sampler-adaptive-total sampler))))))))))
         (sample-pairs pairs)
         (selected-index 0))
    (setf (nl-llm-sampler-adaptive-original-probs sampler) (mapcar #'car original))
    (when (>= target 0.0)
      (setq sample-pairs
            (cl-loop for x in pairs for prob in original
                     collect
                     (if (= (car x) -1.0e+INF)
                         x
                       (let* ((distance (nl-llm-sampler--f32-round
                                         (* (nl-llm-sampler--f32-round
                                             (abs (nl-llm-sampler--f32-round
                                                   (- (car prob) adapted))))
                                            (nl-llm-sampler--f32-round (/ 1.0 0.3)))))
                              (scaled (nl-llm-sampler--f32-round (* 10.0 distance)))
                              (numerator (nl-llm-sampler--f32-round (* scaled distance)))
                              (quotient (nl-llm-sampler--f32-round
                                         (/ numerator
                                            (nl-llm-sampler--f32-round (+ 1.0 distance)))))
                              (score (nl-llm-sampler--f32-round (- 5.0 quotient))))
                         (cons score (cdr x)))))))
    (let* ((ps (nl-llm-sampler--probabilities sample-pairs))
           (i (nl-llm-sampler--discrete-index
               ps (nl-llm-sampler-adaptive-rng sampler))))
      (setq selected-index i))
    (let ((selected-id (cdr (nth selected-index sample-pairs))))
      (if (>= target 0.0)
          (setf (nl-llm-sampler-adaptive-pending-id sampler) selected-id
                (nl-llm-sampler-adaptive-pending-index sampler) selected-index)
        (setf (nl-llm-sampler-adaptive-pending-id sampler) nil
              (nl-llm-sampler-adaptive-pending-index sampler) nil))
      selected-id)))

(defun nl-llm-sampler--mirostat-sample (sampler logits)
  "Sample and update Mirostat version 1 or 2 from LOGITS."
  (let* ((p (nl-llm-sampler-params sampler))
         (version (plist-get p :mirostat))
         (tau (plist-get p :mirostat-tau))
         (eta (plist-get p :mirostat-eta))
         (temp (plist-get p :temperature))
         (values (nl-llm-sampler--logits logits))
         (pairs (cl-loop for value across values for id from 0
                         unless (or (and (plist-get p :ignore-eos)
                                         (eql id (plist-get p :eos-id)))
                                    (and (plist-get p :grammar-mask)
                                         (not (funcall (plist-get p :grammar-mask) id))))
                         collect (let* ((bias (gethash id
                                                      (nl-llm-sampler-logit-bias-map sampler)
                                                      0.0))
                                        (score (nl-llm-sampler--f32-round (+ value bias))))
                                   (cons score id))))
         (pairs (if (<= temp 0.0)
                    (let ((best (car pairs)) (rest (cdr pairs)))
                      (dolist (pair rest)
                        (when (> (car pair) (car best)) (setq best pair)))
                      (mapcar (lambda (pair)
                                (cons (if (= (cdr pair) (cdr best)) (car best) -1.0e+INF)
                                      (cdr pair))) pairs))
                  (mapcar (lambda (pair)
                            (cons (nl-llm-sampler--f32-round (/ (car pair) temp))
                                  (cdr pair))) pairs)))
         (pairs (append (nl-llm-sampler--std-partial-sort pairs (length pairs)) nil))
         (probs (nl-llm-sampler--softmax-f32 pairs))
         (mu (nl-llm-sampler-mirostat-mu sampler)))
    (when (= version 1)
      (let ((sum-tibi 0.0) (sum-ti2 0.0) (m (plist-get p :mirostat-m)) (i 0))
        (while (and (< i (1- m)) (< i (1- (length probs))))
          (let* ((ti-ratio (nl-llm-sampler--f32-round
                            (/ (float (+ i 2)) (float (+ i 1)))))
                 (ti (nl-llm-sampler--f32-round (log ti-ratio)))
                 (bi-ratio (nl-llm-sampler--f32-round
                            (/ (car (nth i probs)) (car (nth (1+ i) probs)))))
                 (bi (nl-llm-sampler--f32-round (log bi-ratio))))
            (setq sum-tibi
                  (nl-llm-sampler--f32-round
                   (+ sum-tibi (nl-llm-sampler--f32-round (* ti bi))))
                  sum-ti2
                  (nl-llm-sampler--f32-round
                   (+ sum-ti2 (nl-llm-sampler--f32-round (* ti ti))))))
          (setq i (1+ i)))
        (let* ((s-hat (nl-llm-sampler--f32-round (/ sum-tibi sum-ti2)))
               (epsilon (nl-llm-sampler--f32-round (- s-hat 1.0)))
               (pow-mu (nl-llm-sampler--f32-round (expt 2.0 mu)))
               (pow-vocab (nl-llm-sampler--f32-round
                           (expt (float (max 1 (length values)))
                                 (nl-llm-sampler--f32-round (- epsilon)))))
               (denom (nl-llm-sampler--f32-round (- 1.0 pow-vocab)))
               (numerator (nl-llm-sampler--f32-round (* epsilon pow-mu)))
               (base (nl-llm-sampler--f32-round (/ numerator denom)))
               (power (nl-llm-sampler--f32-round (/ 1.0 s-hat)))
               (k-value (nl-llm-sampler--f32-round (expt base power)))
               (k (if (and (= k-value k-value) (> s-hat 0.0) (> base 0.0)
                           (<= k-value 2147483647.0))
                      (truncate k-value) 1)))
          (setq pairs (cl-subseq pairs 0 (min (max k 1) (length pairs)))
                probs (nl-llm-sampler--softmax-f32 pairs)))))
    (when (= version 2)
      (let ((kept nil) (ps probs) (candidate-pairs pairs))
        (while (and ps candidate-pairs
                    (<= (nl-llm-sampler--f32-round
                         (- (log (max (caar ps) 1.0e-300) 2.0))) mu))
          (push (car candidate-pairs) kept)
          (setq ps (cdr ps) candidate-pairs (cdr candidate-pairs)))
        (setq pairs (or (nreverse kept) (list (car pairs)))
              probs (nl-llm-sampler--softmax-f32 pairs))))
    (let* ((i (nl-llm-sampler--discrete-index probs (nl-llm-sampler-mirostat-rng sampler)))
           (id (cdr (nth i pairs)))
           (prob (car (nth i probs)))
           (surprise (nl-llm-sampler--f32-round
                      (- (log (max prob 1.0e-300) 2.0)))))
        (setf (nl-llm-sampler-mirostat-mu sampler)
              (nl-llm-sampler--f32-round
               (- mu (nl-llm-sampler--f32-round
                      (* eta (nl-llm-sampler--f32-round (- surprise tau)))))))
        id)))

;;;###autoload
(defun nl-llm-sampler--sequence-suffix-p (sampler sequence)
  "Return non-nil when SEQUENCE is the suffix of SAMPLER history."
  (and sequence (<= (length sequence) (nl-llm-sampler-history-length sampler))
       (let ((wanted (reverse sequence))
             (recent (nl-llm-sampler-history-reverse sampler))
             (matches t))
         (while (and wanted matches)
           (unless (eql (car wanted) (car recent)) (setq matches nil))
           (setq wanted (cdr wanted) recent (cdr recent)))
         matches)))

(defun nl-llm-sampler--reasoning-started (sampler)
  (let* ((p (nl-llm-sampler-params sampler))
         (budget (plist-get p :reasoning-budget-tokens)))
    (setf (nl-llm-sampler-reasoning-remaining sampler) budget
          (nl-llm-sampler-reasoning-force-pos sampler) 0
          (nl-llm-sampler-reasoning-state sampler)
          (if (<= budget 0) 'forcing 'counting))))

(defun nl-llm-sampler--reasoning-utf8-complete-p (sampler id)
  "Return whether accepted token ID ends at a UTF-8 boundary."
  (let ((decoder (plist-get (nl-llm-sampler-params sampler)
                            :reasoning-token-to-piece)))
    (if (not (functionp decoder)) t
      (let ((piece (funcall decoder id)))
        (if (or (not (stringp piece)) (multibyte-string-p piece)) t
          (let* ((length (length piece)) (start (max 0 (- length 4)))
                 (last-lead nil) (i (1- length)))
            (while (and (>= i start) (>= (aref piece i) #x80)
                        (< (aref piece i) #xc0))
              (setq i (1- i)))
            (when (>= i start) (setq last-lead (aref piece i)))
            (or (null last-lead) (< last-lead #xc2) (> last-lead #xf4)
                (let* ((need (cond ((< last-lead #xe0) 2)
                                   ((< last-lead #xf0) 3) (t 4)))
                       (have (- length i)))
                  (>= have need)))))))))

(defun nl-llm-sampler--reasoning-accept (sampler id)
  "Advance SAMPLER's b13726 reasoning-budget state after an accepted token."
  (let* ((p (nl-llm-sampler-params sampler))
         (start (plist-get p :reasoning-budget-start))
         (ends (plist-get p :reasoning-budget-end))
         (state (nl-llm-sampler-reasoning-state sampler))
         (end-match (cl-some (lambda (sequence)
                               (nl-llm-sampler--sequence-suffix-p sampler sequence))
                             ends)))
    (cond
     ((eq state 'idle)
      (when (nl-llm-sampler--sequence-suffix-p sampler start)
        (nl-llm-sampler--reasoning-started sampler)))
     ((memq state '(counting waiting-utf8))
      (if end-match
          (setf (nl-llm-sampler-reasoning-state sampler) 'done)
        (if (eq state 'waiting-utf8)
            (when (nl-llm-sampler--reasoning-utf8-complete-p sampler id)
              (setf (nl-llm-sampler-reasoning-state sampler) 'forcing
                    (nl-llm-sampler-reasoning-force-pos sampler) 0))
          (setf (nl-llm-sampler-reasoning-remaining sampler)
                (1- (nl-llm-sampler-reasoning-remaining sampler)))
          (when (<= (nl-llm-sampler-reasoning-remaining sampler) 0)
            (setf (nl-llm-sampler-reasoning-state sampler)
                  (if (nl-llm-sampler--reasoning-utf8-complete-p sampler id)
                      'forcing 'waiting-utf8)
                  (nl-llm-sampler-reasoning-force-pos sampler) 0)))))
     ((eq state 'forcing)
      (setf (nl-llm-sampler-reasoning-force-pos sampler)
            (1+ (nl-llm-sampler-reasoning-force-pos sampler)))
      (when (or end-match
                (>= (nl-llm-sampler-reasoning-force-pos sampler)
                    (length (plist-get p :reasoning-budget-forced))))
        (setf (nl-llm-sampler-reasoning-state sampler) 'done)))
     ((and (eq state 'done)
           (nl-llm-sampler--sequence-suffix-p sampler start))
      (nl-llm-sampler--reasoning-started sampler)))))

;;;###autoload
(defun nl-llm-sampler-accept (sampler id)
  "Record accepted token ID in SAMPLER history."
  (let ((cell (list id)) (tail (nl-llm-sampler-history-tail sampler)))
    (if tail
        (setcdr tail cell)
      (setf (nl-llm-sampler-history sampler) cell))
    (setf (nl-llm-sampler-history-tail sampler) cell
          (nl-llm-sampler-history-reverse sampler)
          (cons id (nl-llm-sampler-history-reverse sampler))
          (nl-llm-sampler-history-length sampler)
          (1+ (nl-llm-sampler-history-length sampler))))
  (when (and (plist-get (nl-llm-sampler-params sampler) :reasoning-budget-start)
             (plist-get (nl-llm-sampler-params sampler) :reasoning-budget-end)
             (>= (plist-get (nl-llm-sampler-params sampler) :reasoning-budget-tokens) 0))
    (nl-llm-sampler--reasoning-accept sampler id))
  (when (eql id (nl-llm-sampler-adaptive-pending-id sampler))
    (let* ((index (nl-llm-sampler-adaptive-pending-index sampler))
           (prob (nth index (nl-llm-sampler-adaptive-original-probs sampler)))
           (decay (plist-get (nl-llm-sampler-params sampler) :adaptive-decay)))
      (when prob
        (setf (nl-llm-sampler-adaptive-weighted sampler)
              (nl-llm-sampler--f32-round
               (+ prob (nl-llm-sampler--f32-round
                        (* decay (nl-llm-sampler-adaptive-weighted sampler)))))
              (nl-llm-sampler-adaptive-total sampler)
              (nl-llm-sampler--f32-round
               (+ 1.0 (nl-llm-sampler--f32-round
                       (* decay (nl-llm-sampler-adaptive-total sampler)))))))))
  (setf (nl-llm-sampler-adaptive-pending-id sampler) nil
        (nl-llm-sampler-adaptive-pending-index sampler) nil)
  id)

;;;###autoload
(defun nl-llm-sampler-reset (sampler)
  "Clear SAMPLER history and reseed its generator."
  (setf (nl-llm-sampler-history sampler) nil
        (nl-llm-sampler-history-tail sampler) nil
        (nl-llm-sampler-history-reverse sampler) nil
        (nl-llm-sampler-history-length sampler) 0
        (nl-llm-sampler-rng sampler)
        (nl-llm-sampler--mt-seed (plist-get (nl-llm-sampler-params sampler) :seed))
        (nl-llm-sampler-xtc-rng sampler)
        (nl-llm-sampler--mt-seed (plist-get (nl-llm-sampler-params sampler) :seed))
        (nl-llm-sampler-adaptive-rng sampler)
        (nl-llm-sampler--mt-seed (plist-get (nl-llm-sampler-params sampler) :seed))
        (nl-llm-sampler-mirostat-rng sampler)
        (nl-llm-sampler--mt-seed (plist-get (nl-llm-sampler-params sampler) :seed))
        (nl-llm-sampler-adaptive-weighted sampler)
        (/ (plist-get (nl-llm-sampler-params sampler) :adaptive-target)
           (- 1.0 (plist-get (nl-llm-sampler-params sampler) :adaptive-decay)))
        (nl-llm-sampler-adaptive-total sampler)
        (/ 1.0 (- 1.0 (plist-get (nl-llm-sampler-params sampler) :adaptive-decay)))
        (nl-llm-sampler-adaptive-pending-id sampler) nil
        (nl-llm-sampler-adaptive-pending-index sampler) nil
        (nl-llm-sampler-adaptive-original-probs sampler) nil
        (nl-llm-sampler-mirostat-mu sampler)
        (* 2.0 (plist-get (nl-llm-sampler-params sampler) :mirostat-tau))
        (nl-llm-sampler-reasoning-state sampler) 'idle
        (nl-llm-sampler-reasoning-remaining sampler)
        (plist-get (nl-llm-sampler-params sampler) :reasoning-budget-tokens)
        (nl-llm-sampler-reasoning-force-pos sampler) 0)
  sampler)

;;;###autoload
(defun nl-llm-sampler-clone (sampler)
  "Return an independent copy of SAMPLER, including sampling state."
  (let ((history (copy-sequence (nl-llm-sampler-history sampler))))
    (nl-llm-sampler--create :params (copy-tree (nl-llm-sampler-params sampler))
                            :history history :history-tail (last history)
                            :history-reverse (copy-sequence
                                              (nl-llm-sampler-history-reverse sampler))
                            :history-length (nl-llm-sampler-history-length sampler)
                            :logit-bias-map
                            (nl-llm-sampler--make-bias-map
                             (plist-get (nl-llm-sampler-params sampler) :logit-bias))
                            :rng (copy-sequence (nl-llm-sampler-rng sampler))
                            :xtc-rng (copy-sequence (nl-llm-sampler-xtc-rng sampler))
                            :adaptive-rng (copy-sequence (nl-llm-sampler-adaptive-rng sampler))
                            :mirostat-rng (copy-sequence (nl-llm-sampler-mirostat-rng sampler))
                            :adaptive-weighted (nl-llm-sampler-adaptive-weighted sampler)
                            :adaptive-total (nl-llm-sampler-adaptive-total sampler)
                            :adaptive-pending-id (nl-llm-sampler-adaptive-pending-id sampler)
                            :adaptive-pending-index (nl-llm-sampler-adaptive-pending-index sampler)
                            :adaptive-original-probs (copy-sequence (nl-llm-sampler-adaptive-original-probs sampler))
                            :mirostat-mu (nl-llm-sampler-mirostat-mu sampler)
                            :reasoning-state (nl-llm-sampler-reasoning-state sampler)
                            :reasoning-remaining (nl-llm-sampler-reasoning-remaining sampler)
                            :reasoning-force-pos (nl-llm-sampler-reasoning-force-pos sampler))))

(provide 'nl-llm-sampler)
;;; nl-llm-sampler.el ends here
