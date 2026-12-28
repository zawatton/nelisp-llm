;;; nl-llm-sampler.el --- llama.cpp style token sampling -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Code:

(require 'cl-lib)

(cl-defstruct (nl-llm-sampler (:constructor nl-llm-sampler--create))
  params history rng)

(defconst nl-llm-sampler--defaults
  '(:seed #xffffffff :top-k 40 :top-p 0.95 :min-p 0.05 :typical-p 1.0
    :temperature 0.8 :repeat-last-n 64 :repeat-penalty 1.0
    :frequency-penalty 0.0 :presence-penalty 0.0 :min-keep 1
    :ignore-eos nil :eos-id nil :logit-bias nil :grammar-mask nil
    :samplers "top-k; tfs-z; typical; top-p; min-p; temp; dist"
    :sampling-seq nil :dynamic-temperature-range 0.0
    :dynamic-temperature-exponent 1.0))

(defun nl-llm-sampler--parse-seq (sequence)
  "Parse llama.cpp SEQUENCE spelling into sampler names."
  (when (stringp sequence)
    (split-string sequence "[;[:space:]]+" t)))

;;;###autoload
(defun nl-llm-sampler-make (plist)
  "Create a sampler from llama.cpp style parameter PLIST."
  (let* ((p (copy-sequence nl-llm-sampler--defaults))
         (tail plist))
    (while tail
      (setq p (plist-put p (pop tail) (pop tail))))
    (let ((seq (or (plist-get p :sampling-seq) (plist-get p :samplers))))
      (setq p (plist-put p :samplers (nl-llm-sampler--parse-seq seq))))
    (nl-llm-sampler--create :params p :history nil
                            :rng (nl-llm-sampler--mt-seed (plist-get p :seed)))))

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
    logits))

(defun nl-llm-sampler--f32 (bits)
  "Convert IEEE-754 single precision BITS to an Elisp float."
  (let* ((sign (if (< (logand bits #x80000000) 1) 1.0 -1.0))
         (exponent (logand (ash bits -23) 255))
         (mantissa (logand bits #x7fffff)))
    (cond ((= exponent 255) (if (= mantissa 0) (* sign 1.0e+INF) 0.0))
          ((= exponent 0) (* sign mantissa (expt 2.0 -149)))
          (t (* sign (+ 1.0 (/ mantissa 8388608.0)) (expt 2.0 (- exponent 127)))))))

(defun nl-llm-sampler--better (a b)
  (or (> (car a) (car b)) (and (= (car a) (car b)) (< (cdr a) (cdr b)))))

(defun nl-llm-sampler--top-k (pairs k)
  "Return top K PAIRS in descending score order using a bounded heap."
  (if (or (<= k 0) (>= k (length pairs)))
      (sort pairs #'nl-llm-sampler--better)
    (let ((heap (make-vector k nil)) (size 0))
      (dolist (x pairs)
        (if (< size k)
            (let ((i size)) (aset heap i x) (setq size (1+ size))
              (while (> i 0)
                (let ((parent (/ (1- i) 2)))
                  (if (nl-llm-sampler--better (aref heap parent) (aref heap i))
                      (let ((z (aref heap parent))) (aset heap parent (aref heap i)) (aset heap i z) (setq i parent))
                    (setq i 0)))))
          (when (nl-llm-sampler--better x (aref heap 0))
            (aset heap 0 x)
            (let ((i 0) (done nil))
              (while (not done)
                (let* ((l (+ (* 2 i) 1)) (r (1+ l)) (w i))
                  (when (and (< l k) (nl-llm-sampler--better (aref heap w) (aref heap l))) (setq w l))
                  (when (and (< r k) (nl-llm-sampler--better (aref heap w) (aref heap r))) (setq w r))
                  (if (= w i) (setq done t)
                    (let ((z (aref heap i))) (aset heap i (aref heap w)) (aset heap w z) (setq i w)))))))))
      (sort (append heap nil) #'nl-llm-sampler--better))))

(defun nl-llm-sampler--probabilities (pairs)
  (if (null pairs) nil
    (let ((mx (apply #'max (mapcar #'car pairs))) (sum 0.0))
    (setq pairs (mapcar (lambda (x) (let ((v (exp (- (car x) mx)))) (setq sum (+ sum v)) (cons v (cdr x)))) pairs))
      (mapcar (lambda (x) (cons (/ (car x) sum) (cdr x))) pairs))))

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

(defun nl-llm-sampler--mt-next (sampler)
  "Advance SAMPLER's MT19937 and return one unsigned 32-bit result."
  (let* ((state (nl-llm-sampler-rng sampler)) (index (aref state 624)))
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

(defun nl-llm-sampler--uniform (sampler)
  "Advance SAMPLER's mt19937 and return libstdc++ canonical double."
  (let ((first (nl-llm-sampler--mt-next sampler))
        (second (nl-llm-sampler--mt-next sampler)))
    (/ (+ first (* second 4294967296.0)) 18446744073709551616.0)))

(defun nl-llm-sampler--filter-p (pairs cutoff min-keep)
  (let ((cum 0.0) (out nil) (done nil))
    (dolist (x (nl-llm-sampler--probabilities (nl-llm-sampler--top-k pairs 0)))
      (unless done
        (push x out) (setq cum (+ cum (car x)))
        (when (and (>= cum cutoff) (>= (length out) min-keep)) (setq done t))))
    (nreverse out)))

(defun nl-llm-sampler--typical (pairs cutoff min-keep)
  "Apply llama.cpp typical sampling to PAIRS and return retained pairs."
  (if (or (>= cutoff 1.0) (null pairs)) pairs
    (let* ((probabilities (nl-llm-sampler--probabilities pairs))
           (entropy 0.0) (ranked nil) (index 0) (cumulative 0.0) (result nil) (done nil))
      (dolist (x probabilities)
        (when (> (car x) 0.0)
          (setq entropy (+ entropy (* (- (car x)) (log (car x)))))))
      (dolist (x probabilities)
        (let ((prob (car x)))
          (push (list (abs (- (- (log (max prob 1.0e-300))) entropy)) index x) ranked))
        (setq index (1+ index)))
      (setq ranked (sort (nreverse ranked)
                         (lambda (a b) (if (= (car a) (car b)) (< (cadr a) (cadr b)) (< (car a) (car b))))))
      (dolist (entry ranked)
        (unless done
          (let ((x (nth 2 entry)))
            (push (cons (+ (log (max (car x) 1.0e-300)) 0.0) (cdr x)) result)
            (setq cumulative (+ cumulative (car x))))
          (when (and (> cumulative cutoff) (>= (length result) min-keep))
            (setq done t))))
      (nreverse result))))

(defun nl-llm-sampler--prepare (sampler logits)
  (let* ((p (nl-llm-sampler-params sampler)) (v (nl-llm-sampler--logits logits))
         (n (length v)) (hist (nl-llm-sampler-history sampler))
         (lastn (plist-get p :repeat-last-n)) (counts (make-hash-table :test 'eql))
         (pairs nil) (i 0))
    (dolist (id (if (and (> lastn 0) (> (length hist) lastn)) (nthcdr (- (length hist) lastn) hist) hist))
      (puthash id (1+ (gethash id counts 0)) counts))
    (while (< i n)
      (let ((x (aref v i)))
        (when (and (not (and (plist-get p :ignore-eos) (eql i (plist-get p :eos-id))))
                   (or (null (plist-get p :grammar-mask))
                       (funcall (plist-get p :grammar-mask) i)))
          (let ((c (gethash i counts 0)))
            (when (> c 0)
              (setq x (if (> x 0) (/ x (plist-get p :repeat-penalty)) (* x (plist-get p :repeat-penalty))))
              (setq x (- x (* c (plist-get p :frequency-penalty)) (plist-get p :presence-penalty))))
            (let ((bias (assoc i (plist-get p :logit-bias)))) (when bias (setq x (+ x (cdr bias)))))
            (push (cons x i) pairs))))
      (setq i (1+ i)))
    (setq pairs (nreverse pairs))
    (dolist (name (plist-get p :samplers))
      (cond
       ((string= name "top-k") (let ((k (plist-get p :top-k))) (when (> k 0) (setq pairs (nl-llm-sampler--top-k pairs k)))))
       ((string= name "top-p") (when (< (plist-get p :top-p) 1.0) (setq pairs (nl-llm-sampler--filter-p pairs (plist-get p :top-p) (plist-get p :min-keep)))))
       ((string= name "min-p") (when (> (plist-get p :min-p) 0)
                                  (when pairs
                                    (let* ((ordered (nl-llm-sampler--top-k pairs 0))
                                           (mx (caar ordered))
                                           (cut (+ mx (log (plist-get p :min-p))))
                                           (keep (plist-get p :min-keep)) (index 0))
                                      (setq pairs
                                            (cl-loop for x in ordered
                                                     when (or (< index keep) (>= (car x) cut))
                                                     collect x and do (setq index (1+ index))))))))
       ((string= name "typical") (when (< (plist-get p :typical-p) 1.0)
                                    (setq pairs (nl-llm-sampler--typical pairs (plist-get p :typical-p) (plist-get p :min-keep)))))
       ((string= name "temp")
        (let ((temp (plist-get p :temperature)))
          (cond ((<= temp 0)
                 (let ((best (car (nl-llm-sampler--top-k pairs 1))))
                   (setq pairs (mapcar (lambda (x) (cons (if (= (cdr x) (cdr best)) 0.0 -1.0e30) (cdr x))) pairs))))
                ((/= temp 1.0)
                 (setq pairs (mapcar (lambda (x) (cons (/ (car x) temp) (cdr x))) pairs))))))
       ((string= name "dist") nil)
       (t nil)))
    pairs))

;;;###autoload
(defun nl-llm-sampler-probs (sampler logits n)
  "Return up to N (TOKEN . PROBABILITY) candidates for SAMPLER and LOGITS."
  (let ((ps (nl-llm-sampler--probabilities (nl-llm-sampler--prepare sampler logits))))
    (setq ps (sort ps (lambda (a b) (> (car a) (car b)))))
    (cl-subseq ps 0 (min (max n 0) (length ps)))))

;;;###autoload
(defun nl-llm-sampler-sample (sampler logits)
  "Sample one token id from SAMPLER and LOGITS."
  (let* ((pairs (nl-llm-sampler--prepare sampler logits)) (temp (plist-get (nl-llm-sampler-params sampler) :temperature))
         (id (if (or (<= temp 0) (null (member "dist" (plist-get (nl-llm-sampler-params sampler) :samplers))))
                 (cdr (car (nl-llm-sampler--top-k pairs 1)))
               (let* ((ps (nl-llm-sampler--probabilities pairs))
                      (r (nl-llm-sampler--uniform sampler)) (acc 0.0) (found (cdar ps)))
                 (while (and ps (< acc r)) (setq found (cdar ps) acc (+ acc (caar ps)) ps (cdr ps))) found))))
    (unless id (error "Sampler has no allowed candidates"))
    id))

;;;###autoload
(defun nl-llm-sampler-accept (sampler id)
  "Record accepted token ID in SAMPLER history."
  (setf (nl-llm-sampler-history sampler) (append (nl-llm-sampler-history sampler) (list id)))
  id)

;;;###autoload
(defun nl-llm-sampler-reset (sampler)
  "Clear SAMPLER history and reseed its generator."
  (setf (nl-llm-sampler-history sampler) nil
        (nl-llm-sampler-rng sampler)
        (nl-llm-sampler--mt-seed (plist-get (nl-llm-sampler-params sampler) :seed)))
  sampler)

;;;###autoload
(defun nl-llm-sampler-clone (sampler)
  "Return an independent copy of SAMPLER, including sampling state."
  (nl-llm-sampler--create :params (copy-tree (nl-llm-sampler-params sampler))
                          :history (copy-sequence (nl-llm-sampler-history sampler))
                          :rng (copy-sequence (nl-llm-sampler-rng sampler))))

(provide 'nl-llm-sampler)
;;; nl-llm-sampler.el ends here
