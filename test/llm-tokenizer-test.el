;;; llm-tokenizer-test.el --- tokenizer parity checks -*- lexical-binding: t; -*-

(require 'nl-llm-vocab)

(defvar llm-tok-spm-bad 0)
(defvar llm-tok-main-bad 0)
(defvar llm-tok-model-bad 0)
(defvar llm-tok-special-bad 0)

(defun llm-tok--u (raw at n)
  "Read unsigned little-endian integer of N bytes from RAW at AT."
  (let ((v 0) (i 0))
    (while (< i n)
      (setq v (+ v (ash (aref raw (+ at i)) (* 8 i))) i (1+ i)))
    v))

(defun llm-tok--gguf-string (raw at)
  (let* ((n (llm-tok--u raw at 8)) (start (+ at 8)))
    (cons (decode-coding-string (substring raw start (+ start n)) 'utf-8-unix t)
          (+ start n))))

(defun llm-tok--f32 (bits)
  (let* ((negative (/= 0 (logand bits #x80000000)))
         (exp (logand (ash bits -23) 255))
         (mant (logand bits #x7fffff))
         (value (cond ((= exp 0) (* mant (expt 2 -149)))
                      ((= exp 255) 0.0)
                      (t (* (+ 1.0 (/ mant 8388608.0)) (expt 2 (- exp 127)))))))
    (if negative (- value) value)))

(defun llm-tok--gguf-metadata (path)
  "Private metadata-only GGUF reader for tokenizer tests."
  (let ((raw (with-temp-buffer
               (set-buffer-multibyte nil)
               (insert-file-contents-literally path)
               (buffer-string)))
        (at 24) (table (make-hash-table :test 'equal)))
    (unless (string= (substring raw 0 4) "GGUF") (error "Not GGUF: %s" path))
    (dotimes (_ (llm-tok--u raw 16 8))
      (let* ((key-pair (llm-tok--gguf-string raw at))
             (key (car key-pair)) (type-at (cdr key-pair))
             (type (llm-tok--u raw type-at 4)) (p (+ type-at 4)) value)
        (setq at p)
        (if (= type 9)
            (let* ((elem-type (llm-tok--u raw at 4))
                   (count (llm-tok--u raw (+ at 4) 8)) (q (+ at 12))
                   (items (make-vector count nil)))
              (dotimes (i count)
                (pcase elem-type
                  (8 (let ((item (llm-tok--gguf-string raw q)))
                        (aset items i (car item)) (setq q (cdr item))))
                  ((or 0 1 2 3 4 5 6 7 10 11 12)
                   (let* ((sz (pcase elem-type ((or 0 1 7) 1) ((or 2 3) 2)
                                ((or 4 5 6) 4) ((or 10 11 12) 8)))
                          (x (llm-tok--u raw q sz)))
                     (aset items i (if (= elem-type 6) (llm-tok--f32 x) x))
                     (setq q (+ q sz))))
                  (_ (error "Unsupported GGUF array type %d" elem-type))))
              (setq value items at q))
          (pcase type
            (8 (let ((item (llm-tok--gguf-string raw at)))
                  (setq value (car item) at (cdr item))))
            ((or 0 1 2 3 4 5 6 7 10 11 12)
             (let ((sz (pcase type ((or 0 1 7) 1) ((or 2 3) 2)
                         ((or 4 5 6) 4) ((or 10 11 12) 8))))
               (setq value (llm-tok--u raw at sz) at (+ at sz))))
            (_ (error "Unsupported GGUF type %d" type))))
        (puthash key value table)))
    (lambda (key) (gethash key table))))

(defun llm-tok--fixture (path)
  (with-temp-buffer
    (insert-file-contents path)
    (goto-char (point-min))
    (read (current-buffer))))

(let* ((model (or (getenv "LLM_TOKENIZER_GGUF")
                  "/tmp/llama-ref/src/models/ggml-vocab-gpt-2.gguf"))
       (fixture (or (getenv "LLM_TOKENIZER_FIXTURE")
                    "test/fixtures/llm-tokenizer-gpt2.eld"))
       (v (nl-llm-vocab-from-gguf-metadata (llm-tok--gguf-metadata model)))
       (cases (llm-tok--fixture fixture)) (bad 0) (shown 0))
  (dolist (case cases)
    (let* ((text (apply #'string (nth 1 case)))
           (expected (vconcat (nth 2 case)))
           (actual (nl-llm-vocab-encode v text nil t)))
      (unless (equal expected actual)
        (setq bad (1+ bad))
        (when (< shown 20)
          (princ (format "FAIL %s text=%S expected=%S actual=%S\n"
                         (car case) text expected actual))
          (setq shown (1+ shown))))))
  (princ (format "seed=86059539583824 cases=%d differences=%d\n"
                 (length cases) bad))
  (let* ((wpm-model (or (getenv "LLM_TOKENIZER_WPM_GGUF")
                        "/tmp/llama-ref/src/models/ggml-vocab-bert-bge.gguf"))
         (wpm-v (nl-llm-vocab-from-gguf-metadata
                 (llm-tok--gguf-metadata wpm-model)))
         (wpm-cases (llm-tok--fixture
                     (or (getenv "LLM_TOKENIZER_WPM_FIXTURE")
                         "test/fixtures/llm-tokenizer-bert.eld")))
         (wpm-bad 0))
    (dolist (case wpm-cases)
      (let* ((text (apply #'string (nth 1 case)))
             (expected (vconcat (nth 2 case)))
             (actual (nl-llm-vocab-encode wpm-v text nil t)))
        (unless (equal expected actual)
          (setq wpm-bad (1+ wpm-bad))
          (when (< wpm-bad 5)
            (princ (format "FAIL %s text=%S expected=%S actual=%S\n"
                           (car case) text expected actual))))))
    (setq bad (+ bad wpm-bad))
    (princ (format "WPM cases=%d differences=%d\n" (length wpm-cases) wpm-bad)))
  (let* ((first (aref (nl-llm-vocab-byte-ids v) #xc3))
         (second (aref (nl-llm-vocab-byte-ids v) #xa9))
         (stream (nl-llm-vocab-stream v))
         (part1 (and first (funcall stream (vector first))))
         (part2 (and second (funcall stream (vector second))))
         (last (funcall stream nil)))
    (unless (and first second (equal "" part1) (equal "é" part2) (equal "" last))
      (setq bad (1+ bad))
      (princ (format "FAIL stream incomplete UTF-8 boundary %S %S %S\n"
                     part1 part2 last))))
  (let* ((sample (make-string 100000 ?a))
         (started (float-time))
         (tokens (nl-llm-vocab-encode v sample nil nil))
         (elapsed (- (float-time) started)))
    (princ (format "100KB encode: %.3fs, %d tokens\n" elapsed (length tokens))))
  (let* ((cases (llm-tok--fixture "test/fixtures/llm-tokenizer-speed.eld"))
         (speed-bad 0))
    (dolist (case cases)
      (let ((actual (nl-llm-vocab-encode v (make-string (nth 1 case) ?a) nil nil)))
        (unless (equal actual (vconcat (nth 2 case)))
          (setq speed-bad (1+ speed-bad))
          (princ (format "REPEAT FAIL %s expected=%d actual=%d\n"
                         (car case) (length (nth 2 case)) (length actual))))))
    (princ (format "repeat-run reference cases=%d differences=%d\n"
                   (length cases) speed-bad))
    (setq bad (+ bad speed-bad)))
  (setq llm-tok-main-bad bad))

(let* ((v (nl-llm-vocab-from-gguf-metadata
           (llm-tok--gguf-metadata
            "/tmp/llama-ref/src/models/ggml-vocab-llama-spm.gguf")))
       (cases (llm-tok--fixture "test/fixtures/llm-tokenizer-spm.eld"))
       (bad 0))
  (dolist (case cases)
    (let ((expected (vconcat (nth 2 case)))
          (actual (nl-llm-vocab-encode v (apply #'string (nth 1 case)) nil t)))
      (unless (equal expected actual)
        (setq bad (1+ bad))
        (when (<= bad 30)
          (princ (format "SPM FAIL %s expected=%S actual=%S\n"
                         (car case) expected actual))))))
  (princ (format "SPM cases=%d differences=%d\n" (length cases) bad))
  (setq llm-tok-spm-bad bad))

(let* ((bert (nl-llm-vocab-from-gguf-metadata
              (llm-tok--gguf-metadata
               "/tmp/llama-ref/src/models/ggml-vocab-bert-bge.gguf")))
       (spm (nl-llm-vocab-from-gguf-metadata
             (llm-tok--gguf-metadata
              "/tmp/llama-ref/src/models/ggml-vocab-llama-spm.gguf")))
       (phi3 (nl-llm-vocab-from-gguf-metadata
              (llm-tok--gguf-metadata
               "/tmp/llama-ref/src/models/ggml-vocab-phi-3.gguf")))
       (cases (llm-tok--fixture "test/fixtures/llm-tokenizer-special.eld"))
       (bad 0))
  (dolist (case cases)
    (let* ((name (car case)) (add (nth 1 case))
           (parse (nth 2 case))
           (text (apply #'string (nth 3 case)))
           (expected (vconcat (nth 4 case)))
           (v (cond ((string-prefix-p "bert-" name) bert)
                    ((string-prefix-p "phi3-" name) phi3)
                    (t spm)))
           (actual (nl-llm-vocab-encode v text add parse)))
      (unless (equal expected actual)
        (setq bad (1+ bad))
        (princ (format "SPECIAL FAIL %s expected=%S actual=%S\n"
                       name expected actual)))))
  (unless (and (gethash 2 (nl-llm-vocab-eog spm))
               (eq t (gethash 2 (nl-llm-vocab-eog spm))))
    (setq bad (1+ bad))
    (princ "SPECIAL FAIL SPM EOG default id 2\n"))
  (princ (format "special cases=%d differences=%d\n" (length cases) bad))
  (setq llm-tok-special-bad bad))

(let ((cases (append (llm-tok--fixture "test/fixtures/llm-tokenizer-models.eld")
                     (llm-tok--fixture "test/fixtures/llm-tokenizer-extra-models.eld")
                     (llm-tok--fixture "test/fixtures/llm-tokenizer-random-models.eld")
                     (llm-tok--fixture "test/fixtures/llm-tokenizer-nfd.eld")
                     (llm-tok--fixture "test/fixtures/llm-tokenizer-plamo.eld")
                     (llm-tok--fixture "test/fixtures/llm-tokenizer-rwkv.eld")
                     (llm-tok--fixture "/tmp/llm-tokenizer-pre-alias.eld")))
      (last-model nil) (v nil) (bad 0) (shown (make-hash-table :test 'equal)))
  (dolist (case cases)
    (let* ((model (nth 0 case)) (name (nth 1 case))
           (text (apply #'string (nth 2 case)))
           (expected (vconcat (nth 3 case))))
      (condition-case err
          (progn
            (unless (equal model last-model)
              (setq v (nl-llm-vocab-from-gguf-metadata
                       (llm-tok--gguf-metadata
                        (if (file-exists-p model) model
                          (concat "/tmp/llama-ref/src/models/" model))))
                    last-model model)
              (garbage-collect))
            (let ((actual (nl-llm-vocab-encode v text nil t)))
              (unless (equal expected actual)
                (setq bad (1+ bad))
                (when (< (gethash model shown 0) 5)
                  (puthash model (1+ (gethash model shown 0)) shown)
                  (princ (format "MODEL FAIL %s/%s expected=%S actual=%S\n"
                                 model name expected actual))))))
        (error
         (setq bad (1+ bad))
         (when (< (gethash model shown 0) 5)
           (puthash model (1+ (gethash model shown 0)) shown)
           (princ (format "MODEL ERROR %s/%s %S\n" model name err)))))))
  (setq llm-tok-model-bad bad)
  (princ (format "model cases=%d differences=%d\n" (length cases) bad))
  (when (or (> bad 0) (> llm-tok-special-bad 0)
            (> llm-tok-spm-bad 0) (> llm-tok-main-bad 0))
    (kill-emacs 1)))

;;; llm-tokenizer-test.el ends here
