;; -*- lexical-binding: t; -*-
(load (expand-file-name "../lisp/nl-llm-sampler.el"
                        (file-name-directory (or load-file-name buffer-file-name
                                                 default-directory))) nil t)
(defvar x 0)
(defun nx () (setq x (logand (logxor x (ash x 13)) #xffffffff) x (logxor x (ash x -17)) x (logand (logxor x (ash x 5)) #xffffffff)))
(defun ln (f) (with-temp-buffer (insert-file-contents f) (split-string (buffer-string) "\n" t)))
(let ((rs (ln (getenv "REF"))) (n 0) (bad 0) by)
 (dolist (l (ln (getenv "IN")))
  (let* ((f (vconcat (split-string l "\t"))) (F (lambda (i) (float (string-to-number (aref f i))))) (I (lambda (i) (string-to-number (aref f i))))
         (kind (aref f 1)) (nv (funcall I 3)) (sc (funcall F 4)) (out (aref f 0))
         (sm (mapcar (lambda (s) (cdr (assoc s '(("penalties" . "penalties") ("dry" . "dry") ("top_n_sigma" . "top-n-sigma") ("top_k" . "top-k") ("typ_p" . "typical") ("top_p" . "top-p") ("min_p" . "min-p") ("xtc" . "xtc") ("temperature" . "temp"))))) (split-string (aref f 2) ",")))
         (r (condition-case e
                (let ((s (nl-llm-sampler-make
                          (list :seed (funcall I 6) :top-k (funcall I 7) :top-p (funcall F 8) :min-p (funcall F 9) :typical-p (funcall F 10) :temperature (funcall F 11)
                                :dynamic-temperature-range (funcall F 12) :dynamic-temperature-exponent (funcall F 13) :repeat-last-n (funcall I 14) :repeat-penalty (funcall F 15) :frequency-penalty (funcall F 16) :presence-penalty (funcall F 17)
                                :min-keep (funcall I 18) :top-n-sigma (funcall F 19) :xtc-probability (funcall F 20) :xtc-threshold (funcall F 21) :dry-multiplier (funcall F 22) :dry-base (funcall F 23) :dry-allowed-length (funcall I 24) :dry-penalty-last-n (funcall I 25)
                                :dry-sequence-breakers '((1) (2 3)) :mirostat (cond ((equal kind "miro1") 1) ((equal kind "miro2") 2) (t 0)) :mirostat-tau (funcall F 26) :mirostat-eta (funcall F 27) :adaptive-target (funcall F 28) :adaptive-decay (funcall F 29)
                                :logit-bias (unless (equal (aref f 30) "-") (mapcar (lambda (p) (let ((q (split-string p ":"))) (cons (string-to-number (car q)) (float (string-to-number (cadr q)))))) (split-string (aref f 30) ",")))
                                :samplers (append sm (list (if (equal kind "adapt") "adaptive-p" "dist")))))))
                  (setq x (funcall I 5))
                  (dotimes (_ (funcall I 31)) (let ((v (make-vector nv 0.0))) (dotimes (i nv) (aset v i (/ (- (% (nx) 8192) 4096) sc))) (let ((id (nl-llm-sampler-sample s v))) (setq out (format "%s %s" out id)) (nl-llm-sampler-accept s id))))
                  out) (error (format "%s ERR %S" out e)))) (ref (pop rs)))
    (setq n (1+ n))
    (unless (equal r ref) (setq bad (1+ bad))
      (let ((cc (assoc kind by))) (if cc (setcdr cc (1+ (cdr cc))) (push (cons kind 1) by)))
      (princ (format "BAD %s\n" (aref f 0))) (when (<= bad 4) (princ (format "CASE %s\n ref %s\n got %s\n" (mapconcat #'identity (append f nil) " ") ref (substring r 0 (min 160 (length r)))))))))
 (princ (format "%d cases, %d differ %S\n" n bad by)))
