;; -*- lexical-binding: t; -*-
;;; sampler-speed.el --- large-vocabulary sampler timings -*-

(require 'nl-llm-sampler)

(defconst sampler-speed-vocabulary-size 151936)
(defconst sampler-speed-repeats 7)

(defun sampler-speed--logits ()
  "Build a deterministic, non-constant test vector at the target vocabulary size."
  (let ((v (make-vector sampler-speed-vocabulary-size 0.0)) (i 0))
    (while (< i sampler-speed-vocabulary-size)
      (aset v i (/ (- (% (* i 7919) 8191) 4096) 256.0))
      (setq i (1+ i)))
    v))

(defun sampler-speed--median (values)
  "Return median of VALUES."
  (let* ((sorted (sort (copy-sequence values) #'<))
         (n (length sorted)))
    (if (= (% n 2) 1)
        (nth (/ n 2) sorted)
      (/ (+ (nth (/ n 2) sorted) (nth (1- (/ n 2)) sorted)) 2.0))))

(defun sampler-speed--measure (name params logits)
  "Print median milliseconds per token for NAME with PLIST PARAMS."
  (let ((sampler (nl-llm-sampler-make params)) (times nil) (i 0))
    (dotimes (_ 2)
      (nl-llm-sampler-accept sampler (nl-llm-sampler-sample sampler logits)))
    (while (< i sampler-speed-repeats)
      (let ((start (float-time)))
        (nl-llm-sampler-accept sampler (nl-llm-sampler-sample sampler logits))
        (push (* 1000.0 (- (float-time) start)) times))
      (setq i (1+ i)))
    (message "%-18s %8.2f ms/token (median of %d)"
             name (sampler-speed--median times) sampler-speed-repeats)))

(let* ((only (getenv "SAMPLER_SPEED_ONLY"))
       (logits (sampler-speed--logits))
       (cases `(("defaults" nil)
                ("greedy/top-k=1" (:samplers ("top-k" "dist") :top-k 1))
                ("penalties + DRY"
                 (:samplers ("penalties" "dry" "top-k" "dist") :top-k 40
                  :repeat-last-n 64 :repeat-penalty 1.1 :frequency-penalty 0.1
                  :presence-penalty 0.2 :dry-multiplier 1.0 :dry-base 1.5
                  :dry-allowed-length 2 :dry-penalty-last-n 64
                  :dry-sequence-breakers ((1) (2 3))))
                ("mirostat 2"
                 (:mirostat 2 :mirostat-tau 5.0 :mirostat-eta 0.1
                  :temperature 0.8 :seed 42))
                ("top-k=0" (:samplers ("top-k" "dist") :top-k 0)))))
  (message "Sampler speed, %d logits, byte-compiled Emacs, %d samples"
           sampler-speed-vocabulary-size sampler-speed-repeats)
  (dolist (case cases)
    (when (or (null only) (string= only (car case)))
      (sampler-speed--measure (car case) (cadr case) logits))))

;;; sampler-speed.el ends here
