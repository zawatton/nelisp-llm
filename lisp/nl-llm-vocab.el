;;; nl-llm-vocab.el --- GGUF tokenizer runtime  -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
;; Source of truth: llama.cpp tag b13726, src/llama-vocab.cpp.

;;; Code:

(require 'cl-lib)
(require 'nl-llm-unicode-data)
(require 'ucs-normalize)

(cl-defstruct (nl-llm-vocab (:constructor nl-llm-vocab--make))
  model pre pieces scores attrs ids merges byte-ids eog special special-ids
  trie add-bos add-eos add-sep nfc lowercase strip-accents byte-encode
  byte-symbols symbol-bytes)

(defun nl-llm-vocab--get (getter name &optional default)
  "Read NAME from metadata GETTER, returning DEFAULT when absent."
  (let ((v (funcall getter (concat "tokenizer.ggml." name))))
    (if (null v) default v)))

(defun nl-llm-vocab--bool (getter name)
  "Read boolean metadata NAME from GETTER as a Lisp boolean."
  (let ((value (nl-llm-vocab--get getter name nil)))
    (and value (if (numberp value) (/= value 0) value))))

(defun nl-llm-vocab--bool-default (getter name default)
  "Read NAME from GETTER, using DEFAULT only when the key is absent."
  (let ((value (funcall getter (concat "tokenizer.ggml." name))))
    (if (null value) default (if (numberp value) (/= value 0) value))))

(defun nl-llm-vocab--bytes (s)
  "Return the UTF-8 bytes of S as an unibyte string."
  (if (multibyte-string-p s)
      (encode-coding-string s 'utf-8 t)
    s))

(defun nl-llm-vocab--build-trie (pieces)
  "Build a longest-prefix token trie from PIECES."
  (let ((root (make-hash-table :test 'eql)) (n (length pieces)))
    (dotimes (id n)
      (let* ((text (aref pieces id)) (node root))
        (when (stringp text)
          (dotimes (i (length text))
            (let* ((c (aref text i)) (child (gethash c node)))
              (unless child
                (setq child (make-hash-table :test 'eql))
                (puthash c child node))
              (setq node child)))
          (puthash :id id node))))
    root))

(defun nl-llm-vocab--rwkv-unescape (text)
  "Decode the b13726 RWKV escaped byte spelling TEXT."
  (let* ((raw (nl-llm-vocab--bytes text)) (i 0) (n (length raw))
         (out (unibyte-string)))
    (while (< i n)
      (let ((c (aref raw i)))
        (setq i (1+ i))
        (if (/= c ?\\)
            (setq out (concat out (unibyte-string c)))
          (if (>= i n)
              (setq out (concat out (unibyte-string ?\\)))
            (let ((e (aref raw i)))
              (setq i (1+ i))
              (cond
               ((= e ?t) (setq out (concat out (unibyte-string ?\t))))
               ((= e ?n) (setq out (concat out (unibyte-string ?\n))))
               ((= e ?r) (setq out (concat out (unibyte-string ?\r))))
               ((and (= e ?x) (<= (+ i 2) n))
                (setq out (concat out
                                  (unibyte-string
                                   (string-to-number (decode-coding-string
                                                      (substring raw i (+ i 2)) 'ascii) 16)))
                      i (+ i 2)))
               (t (setq out (concat out (unibyte-string e)))))))))
    out)))

(defun nl-llm-vocab--build-rwkv-trie (pieces)
  "Build a byte trie for escaped RWKV PIECES."
  (let ((root (make-hash-table :test 'eql)))
    (dotimes (id (length pieces))
      (let ((bytes (nl-llm-vocab--rwkv-unescape (aref pieces id))) (node root))
        (dotimes (i (length bytes))
          (let* ((byte (aref bytes i)) (child (gethash byte node)))
            (unless child (setq child (make-hash-table :test 'eql)) (puthash byte child node))
            (setq node child)))
        (puthash :id id node)))
    root))

(defun nl-llm-vocab-from-gguf-metadata (getter)
  "Build a vocabulary from GGUF metadata via GETTER (KEY -> value)."
  (let* ((model (nl-llm-vocab--get getter "model"))
         (pre (or (nl-llm-vocab--get getter "pre") "default"))
         (pieces (nl-llm-vocab--get getter "tokens"))
         (scores (nl-llm-vocab--get getter "scores"))
         (attrs (nl-llm-vocab--get getter "token_type"))
         (merges0 (nl-llm-vocab--get getter "merges"))
         (ids (make-hash-table :test 'equal :size (max 1 (length pieces))))
         (merges (make-hash-table :test 'equal :size (max 1 (length merges0))))
         (byte-ids (make-vector 256 nil))
         (byte-symbols (make-vector 256 nil))
         (symbol-bytes (make-hash-table :test 'eql :size 256))
         (special (make-hash-table :test 'equal))
         (special-ids (make-hash-table :test 'equal))
         (eog (make-hash-table :test 'eql))
         (n (length pieces)))
    (unless (and (stringp model) (vectorp pieces))
      (error "GGUF tokenizer metadata lacks model or token array"))
    (dotimes (i n)
      (let* ((s (aref pieces i)) (a (if (and attrs (< i (length attrs))) (aref attrs i) 2)))
        (when (stringp s)
          (puthash s i ids)
          (when (memq a '(2 3 4)) (puthash s i special))
          (when (= a 6)
            (when (and (= (length s) 6) (string-match "\\`<0x\\([[:xdigit:]][[:xdigit:]]\\)>\\'" s))
              (let ((byte (string-to-number (match-string 1 s) 16)))
                (unless (aref byte-ids byte) (aset byte-ids byte i))))))))
    (let ((byte-encode (member model '("gpt2" "hybriddna"))))
    (when byte-encode
      (let ((next 256))
        (dotimes (b 256)
          (let ((cp (if (or (and (<= 33 b) (<= b 126))
                            (and (<= 161 b) (<= b 172))
                            (and (<= 174 b) (<= b 255)))
                        b (prog1 next (setq next (1+ next))))))
            (aset byte-symbols b (char-to-string cp))
            (puthash cp b symbol-bytes)))))
    (when byte-encode
      (dotimes (b 256)
        (let ((id (gethash (aref byte-symbols b) ids)))
          (when id (aset byte-ids b id)))))
    (when (vectorp merges0)
      (dotimes (i (length merges0))
        (let ((m (aref merges0 i)))
          (when (stringp m) (puthash m i merges)))))
    (let ((get-id (lambda (key default)
                    (let ((v (nl-llm-vocab--get getter key default)))
                      (if (and (integerp v) (<= 0 v) (< v n)) v default)))))
      (dolist (k '("eos_token_id" "eot_token_id" "eom_token_id"))
        (let ((id (funcall get-id k nil)))
          (when id (puthash id t eog) (puthash k id special-ids))))
      (dolist (k '("bos_token_id" "unk_token_id" "sep_token_id" "pad_token_id"
                   "mask_token_id" "fim_pre_token_id" "fim_suf_token_id"
                   "fim_mid_token_id" "fim_pad_token_id" "fim_rep_token_id" "fim_sep_token_id"))
        (let ((id (funcall get-id k nil))) (when id (puthash k id special-ids))))
      (let ((defaults
             (cond ((equal model "llama") '(("bos_token_id" . 1) ("eos_token_id" . 2) ("unk_token_id" . 0)))
                   ((equal model "t5") '(("eos_token_id" . 1) ("unk_token_id" . 2) ("pad_token_id" . 0)))
                   ((member model '("gpt2" "hybriddna" "whitespace"))
                    '(("bos_token_id" . 11) ("eos_token_id" . 11)))
                   ((member model '("plamo2" "plamo3"))
                    '(("bos_token_id" . 1) ("eos_token_id" . 2)
                      ("unk_token_id" . 0) ("pad_token_id" . 3))))))
        (dolist (entry defaults)
          (unless (gethash (car entry) special-ids)
            (when (< (cdr entry) n)
              (puthash (car entry) (cdr entry) special-ids)))))
      (when (equal model "bert")
        (dolist (entry '(("bos_token_id" . 101) ("unk_token_id" . 100)
                         ("sep_token_id" . 102) ("pad_token_id" . 0)
                         ("mask_token_id" . 103)))
          (unless (gethash (car entry) special-ids)
            (puthash (car entry) (cdr entry) special-ids)))
        (unless (nl-llm-vocab--get getter "add_sep" nil)
          (puthash "add_sep" t special-ids)))
      (when (equal model "llama")
        (unless (gethash "bos_token_id" special-ids) (puthash "bos_token_id" 1 special-ids)))
      (let ((eos (gethash "eos_token_id" special-ids)))
        (when eos (puthash eos t eog)))
      (nl-llm-vocab--make
       :model model :pre pre :pieces pieces :scores scores :attrs attrs
       :ids ids :merges merges :byte-ids byte-ids :eog eog :special special
       :special-ids special-ids
       :trie (cond ((equal model "bert") (nl-llm-vocab--build-trie pieces))
                   ((equal model "rwkv") (nl-llm-vocab--build-rwkv-trie pieces)))
       :byte-encode byte-encode :byte-symbols byte-symbols :symbol-bytes symbol-bytes
       :add-bos (nl-llm-vocab--bool-default getter "add_bos"
                                               (or (member model '("llama" "bert"))
                                                   (member pre '("llama3" "llama-v3" "llama-bpe"
                                                                 "falcon3" "falcon-h1" "midm-2.0"
                                                                 "jina-v5-nano" "lfm2" "tekken"
                                                                 "pixtral" "tekken-num3" "chameleon"
                                                                 "nemotron-3.5-embed"))))
       :add-eos (nl-llm-vocab--bool-default getter "add_eos"
                                               (equal model "t5"))
       :add-sep (nl-llm-vocab--bool-default
                 getter "add_sep"
                 (or (equal model "bert")
                     (member pre '("jina-v1-en" "jina-v2-code" "roberta-bpe"))))
       :nfc (nl-llm-vocab--bool getter "normalizer.nfc")
       :lowercase (nl-llm-vocab--bool-default getter "normalizer.lowercase"
                                                (equal model "bert"))
       :strip-accents (nl-llm-vocab--bool-default getter "normalizer.strip_accents"
                                                     (equal model "bert")))))))

(defun nl-llm-vocab-piece (v id)
  "Return token ID from V as an unibyte string."
  (unless (and (integerp id) (<= 0 id) (< id (length (nl-llm-vocab-pieces v))))
    (error "Token id out of range: %S" id))
  (if (equal (nl-llm-vocab-model v) "rwkv")
      (nl-llm-vocab--rwkv-unescape (aref (nl-llm-vocab-pieces v) id))
    (nl-llm-vocab--bytes (aref (nl-llm-vocab-pieces v) id))))

(defun nl-llm-vocab--id (v text)
  (gethash text (nl-llm-vocab-ids v)))

(defun nl-llm-vocab--direct-id (v text)
  "Return V's direct token id for raw TEXT, respecting byte encoding."
  (if (nl-llm-vocab-byte-encode v)
      (let* ((bytes (nl-llm-vocab--bytes text)) (i 0) (parts nil))
        (while (< i (length bytes))
          (push (aref (nl-llm-vocab-byte-symbols v) (aref bytes i)) parts)
          (setq i (1+ i)))
        (nl-llm-vocab--id v (apply #'concat (nreverse parts))))
    (nl-llm-vocab--id v text)))

(defun nl-llm-vocab--heap-put (heap size item)
  "Insert ITEM into rank min-heap HEAP and return the new SIZE."
  (let ((i size) (done nil))
    (while (and (> i 0) (not done))
      (let ((parent (/ (1- i) 2)))
        (if (not (nl-llm-vocab--heap-less-p item (aref heap parent)))
            (setq done t)
          (aset heap i (aref heap parent))
          (setq i parent))))
    (aset heap i item)
    (1+ size)))

(defun nl-llm-vocab--heap-less-p (left right)
  "Return non-nil when heap pair LEFT precedes RIGHT by rank then position."
  (or (< (aref left 0) (aref right 0))
      (and (= (aref left 0) (aref right 0))
           (< (aref left 1) (aref right 1)))))

(defun nl-llm-vocab--heap-take (heap size)
  "Remove the minimum entry from HEAP and return (ITEM . NEW-SIZE)."
  (let ((top (aref heap 0)) (last (aref heap (1- size))) (count (1- size)))
    (when (> count 0)
      (let ((i 0) (done nil))
        (while (and (not done) (< (1+ (* 2 i)) count))
          (let* ((left (1+ (* 2 i)))
                 (right (1+ left))
                 (child (if (and (< right count)
                                 (nl-llm-vocab--heap-less-p (aref heap right)
                                                           (aref heap left))) right left)))
            (if (nl-llm-vocab--heap-less-p last (aref heap child))
                (setq done t)
              (aset heap i (aref heap child))
              (setq i child))))
        (aset heap i last)))
    (cons top count)))

(defun nl-llm-vocab--special-at (v text pos)
  "Return (END . ID) for the longest special token at POS, or nil."
  (let ((best nil))
    (maphash (lambda (s id)
               (when (and (<= (+ pos (length s)) (length text))
                          (equal s (substring text pos (+ pos (length s)))))
                 (when (or (null best) (> (length s) (- (car best) pos)))
                   (setq best (cons (+ pos (length s)) id)))))
             (nl-llm-vocab-special v))
    best))

(defun nl-llm-vocab--word-chunks (text)
  "Split TEXT into pieces at basic llama.cpp pre-token boundaries."
  (let ((i 0) (n (length text)) (start 0) out)
    (while (< i n)
      (let* ((c (aref text i))
             (kind (cond ((nl-llm-unicode-space-p c) 0)
                         ((nl-llm-unicode-digit-p c) 1)
                         ((nl-llm-unicode-letter-p c) 2)
                         (t 3))))
        (setq start i i (1+ i))
        (while (and (< i n)
                    (let ((d (aref text i)))
                      (or (and (= kind 2) (nl-llm-unicode-letter-p d))
                          (and (= kind 1) (nl-llm-unicode-digit-p d))
                          (and (= kind 0) (nl-llm-unicode-space-p d))
                          (and (= kind 3) (not (or (nl-llm-unicode-space-p d)
                                                    (nl-llm-unicode-digit-p d)
                                                    (nl-llm-unicode-letter-p d)))))))
          (setq i (1+ i)))
        (push (substring text start i) out)))
    (nreverse out)))

(defun nl-llm-vocab--gpt2-chunks (text)
  "Split TEXT with the GPT-2 regex rules from b13726."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let* ((start i) (c (aref text i))
             (contraction
              (and (= c ?') (< (1+ i) n)
                   (let ((rest (downcase (substring text (1+ i)))) found)
                     (dolist (suffix '("re" "ve" "ll" "s" "t" "m" "d"))
                       (when (and (null found) (string-prefix-p suffix rest))
                         (setq found suffix)))
                     found))))
        (if contraction
            (progn
              (setq i (+ i 1 (length contraction)))
              (push (substring text start i) out))
          (let* ((space-prefix (and (= c ?\s) (< (1+ i) n)))
                 (base (if space-prefix (aref text (1+ i)) c))
                 (kind (cond ((nl-llm-unicode-letter-p base) 1)
                             ((nl-llm-unicode-digit-p base) 2)
                             ((nl-llm-unicode-space-p base) 3)
                             (t 4))))
            (when (and space-prefix (/= kind 2) (/= kind 3)) (setq i (1+ i)))
            (if (= kind 3)
                (let ((j i))
                  (while (and (< j n) (nl-llm-unicode-space-p (aref text j)))
                    (setq j (1+ j)))
                  (setq i (if (and (< j n) (> (- j i) 1)) (1- j) j)))
              (setq i (1+ i))
              (while (and (< i n)
                          (pcase kind
                            (1 (nl-llm-unicode-letter-p (aref text i)))
                            (2 (nl-llm-unicode-digit-p (aref text i)))
                            (4 (not (or (nl-llm-unicode-space-p (aref text i))
                                        (nl-llm-unicode-letter-p (aref text i))
                                        (nl-llm-unicode-digit-p (aref text i)))))))
                (setq i (1+ i))))
            (push (substring text start i) out)))))
    (nreverse out)))

(defun nl-llm-vocab--num1-chunks (text &optional split-newlines max-digits)
  "Split number runs into MAX-DIGITS chunks around GPT-2 text chunks."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (if (or (nl-llm-unicode-digit-p (aref text i))
              (and split-newlines
                   (or (= (aref text i) ?\n) (= (aref text i) ?\r))))
          (progn
            (when (< start i)
              (setq out (nconc out (nl-llm-vocab--gpt2-chunks (substring text start i)))))
            (if (nl-llm-unicode-digit-p (aref text i))
                (let ((end i) (limit (or max-digits 1)))
                  (while (and (< i n) (< (- i end) limit)
                              (nl-llm-unicode-digit-p (aref text i)))
                    (setq i (1+ i)))
                  (setq out (nconc out (list (substring text end i))) start i))
              (setq out (nconc out (list (char-to-string (aref text i)))))
              (setq i (1+ i) start i)))
        (setq i (1+ i))))
    (when (< start n)
      (setq out (nconc out (nl-llm-vocab--gpt2-chunks (substring text start n)))))
    out))

(defun nl-llm-vocab--falcon-chunks (text)
  "Split Falcon input around newlines and groups of three numbers."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let ((c (aref text i)) (start i))
        (cond
         ((nl-llm-unicode-space-p c)
          (let ((end i))
            (while (and (< end n) (nl-llm-unicode-space-p (aref text end)))
              (setq end (1+ end)))
            (if (string-match-p "[\r\n]" (substring text i end))
                (progn
                  (setq i end)
                  (setq out (nconc out (list (substring text start i)))))
              (progn
              (if (and (< end n) (nl-llm-unicode-digit-p (aref text end)))
                  (progn
                    (setq i end)
                    (while (and (< i n) (nl-llm-unicode-digit-p (aref text i)))
                      (setq i (1+ i)))
                    (setq out (nconc out (nl-llm-vocab--gpt2-chunks
                                          (substring text start i)))))
                (setq i (1+ i))
                (while (and (< i n) (not (nl-llm-unicode-digit-p (aref text i)))
                            (/= (aref text i) ?\n) (/= (aref text i) ?\r))
                  (setq i (1+ i)))
                (setq out (nconc out (nl-llm-vocab--gpt2-chunks
                                      (substring text start i)))))))))
         ((or (= c ?\n) (= c ?\r))
          (while (and (< i n) (or (= (aref text i) ?\n) (= (aref text i) ?\r)))
            (setq i (1+ i)))
          (setq out (nconc out (list (substring text start i)))))
         ((nl-llm-unicode-digit-p c)
          (while (and (< i n) (< (- i start) 3)
                      (nl-llm-unicode-digit-p (aref text i)))
            (setq i (1+ i)))
          (setq out (nconc out (list (substring text start i)))))
         (t
          (setq i (1+ i))
          (while (and (< i n) (not (nl-llm-unicode-digit-p (aref text i)))
                      (/= (aref text i) ?\n) (/= (aref text i) ?\r))
            (setq i (1+ i)))
          (setq out (nconc out (nl-llm-vocab--gpt2-chunks (substring text start i))))))))
    out))

(defun nl-llm-vocab--gemma4 (v text)
  "Encode Gemma 4 text by whole-line BPE after metaspace escaping."
  (let* ((text (replace-regexp-in-string " " "▁" text t t))
         (i 0) (n (length text)) (start 0) out)
    (while (< i n)
      (if (= (aref text i) ?\n)
          (progn
            (when (< start i)
              (setq out (nconc out (nl-llm-vocab--bpe v (substring text start i)))))
            (setq start i)
            (while (and (< i n) (= (aref text i) ?\n)) (setq i (1+ i)))
            (setq out (nconc out (nl-llm-vocab--bpe v (substring text start i))) start i))
        (setq i (1+ i))))
    (when (< start n)
      (setq out (nconc out (nl-llm-vocab--bpe v (substring text start n)))))
    out))

(defun nl-llm-vocab--bpe (v text)
  "Apply ranked adjacent merges to TEXT and return ids."
  (let* ((bytes (nl-llm-vocab--bytes text))
         (parts (if (nl-llm-vocab-byte-encode v)
                    (let (out)
                      (dotimes (i (length bytes))
                        (push (aref (nl-llm-vocab-byte-symbols v) (aref bytes i)) out))
                      (nreverse out))
                  (mapcar #'char-to-string (string-to-list text))))
         (n (length parts)) (nodes (vconcat parts))
         (prev (make-vector n nil)) (next (make-vector n nil))
         (version (make-vector n 0)) (heap (make-vector (+ 4 (* 3 n)) nil))
         (hsize 0) (i 0) (out nil))
    (while (< i n)
      (when (> i 0) (aset prev i (1- i)))
      (when (< (1+ i) n) (aset next i (1+ i)))
      (setq i (1+ i)))
    (setq i 0)
    (while (< (1+ i) n)
      (let ((rank (gethash (concat (aref nodes i) " " (aref nodes (1+ i)))
                           (nl-llm-vocab-merges v))))
        (when rank
          (setq hsize
                (nl-llm-vocab--heap-put
                 heap hsize (vector rank i (1+ i) 0 0)))))
      (setq i (1+ i)))
    (while (> hsize 0)
      (let* ((pair-size (nl-llm-vocab--heap-take heap hsize))
             (pair (car pair-size)) (left (aref pair 1)) (right (aref pair 2)))
        (setq hsize (cdr pair-size))
        (when (and (eq (aref next left) right)
                   (= (aref pair 3) (aref version left))
                   (= (aref pair 4) (aref version right)))
          (aset nodes left (concat (aref nodes left) (aref nodes right)))
          (aset next left (aref next right))
          (when (aref next right) (aset prev (aref next right) left))
          (aset next right nil)
          (aset version left (1+ (aref version left)))
          (aset version right (1+ (aref version right)))
          (let ((before (aref prev left)) (after (aref next left)))
            (when before
              (let ((rank (gethash (concat (aref nodes before) " " (aref nodes left))
                                   (nl-llm-vocab-merges v))))
                (when rank
                  (setq hsize (nl-llm-vocab--heap-put
                               heap hsize (vector rank before left
                                                  (aref version before) (aref version left)))))))
            (when after
              (let ((rank (gethash (concat (aref nodes left) " " (aref nodes after))
                                   (nl-llm-vocab-merges v))))
                (when rank
                  (setq hsize (nl-llm-vocab--heap-put
                               heap hsize (vector rank left after
                                                  (aref version left) (aref version after)))))))))))
    (setq i 0)
    (while (and (< i n) (aref prev i)) (setq i (1+ i)))
    (while (and i (< i n))
      (let* ((p (aref nodes i)) (id (nl-llm-vocab--id v p)))
        (if id
            (push id out)
          (let ((b (nl-llm-vocab--bytes p)))
            (dotimes (j (length b))
              (let ((byte-id (aref (nl-llm-vocab-byte-ids v) (aref b j))))
                (unless byte-id (error "No token for byte %02x" (aref b j)))
                (push byte-id out)))))
        (setq i (aref next i))))
    (nreverse out)))

(defun nl-llm-vocab--han-p (c)
  "Return non-nil for the Han ranges used by llama.cpp WPM."
  (or (and (<= #x4e00 c) (<= c #x9fff))
      (and (<= #x3400 c) (<= c #x4dbf))
      (and (<= #x20000 c) (<= c #x2a6df))
      (and (<= #x2a700 c) (<= c #x2b73f))
      (and (<= #x2b740 c) (<= c #x2b81f))
      (and (<= #x2b920 c) (<= c #x2ceaf))
      (and (<= #xf900 c) (<= c #xfaff))
      (and (<= #x2f800 c) (<= c #x2fa1f))))

(defun nl-llm-vocab--wpm-word-chunks (v text)
  "Normalize TEXT and return the Basic WordPiece Model words."
  (let ((i 0) (n (length text)) (lower (nl-llm-vocab-lowercase v))
        (strip (nl-llm-vocab-strip-accents v)) (word "") out)
    (while (< i n)
      (let* ((original (aref text i))
             (chars (string-to-list
                     (if strip (ucs-normalize-NFD-string (char-to-string original))
                       (char-to-string original)))))
        (dolist (c chars)
          (let ((space (nl-llm-unicode-space-p c))
                (skip (or (= c 0) (= c #xfffd) (nl-llm-unicode-control-p c)
                          (and strip (nl-llm-unicode-mark-p c))))
                (split (or (nl-llm-unicode-punct-p c)
                           (and (< c #x7f) (nl-llm-unicode-symbol-p c))
                           (nl-llm-vocab--han-p c))))
            (cond
             (space
              (when (> (length word) 0) (push word out) (setq word "")))
             (skip nil)
             (split
              (when (> (length word) 0) (push word out) (setq word ""))
              (push (char-to-string (if lower (downcase c) c)) out))
             (t (setq word (concat word (char-to-string (if lower (downcase c) c))))))))
        (setq i (1+ i))))
    (when (> (length word) 0) (push word out))
    (nreverse out)))

(defun nl-llm-vocab--wpm-word (v word)
  "WordPiece-encode WORD with V, returning nil if it is unsegmentable."
  (let* ((text (concat "▁" word)) (trie (nl-llm-vocab-trie v))
         (i 0) (n (length text)) out failed)
    (while (and (< i n) (not failed))
      (let ((node trie) (j i) (best nil) (best-end nil))
        (while (and (< j n) (setq node (gethash (aref text j) node)))
          (setq j (1+ j))
          (let ((id (gethash :id node)))
            (when id (setq best id best-end j))))
        (if best
            (progn (push best out) (setq i best-end))
          (setq failed t))))
    (unless failed (nreverse out))))

(defun nl-llm-vocab--wpm (v text)
  "Encode TEXT with the b13726 WordPiece path."
  (let ((unknown (gethash "unk_token_id" (nl-llm-vocab-special-ids v))) out)
    (dolist (word (nl-llm-vocab--wpm-word-chunks v text))
      (let ((parts (nl-llm-vocab--wpm-word v word)))
        (if parts
            (setq out (nconc out parts))
          (unless unknown (error "WPM vocabulary has no unknown token"))
          (setq out (nconc out (list unknown))))))
    out))

(defun nl-llm-vocab--rwkv (v text)
  "Encode TEXT by longest byte match with the b13726 RWKV trie."
  (let* ((bytes (nl-llm-vocab--bytes text)) (n (length bytes))
         (trie (nl-llm-vocab-trie v)) (i 0) out)
    (while (< i n)
      (let ((node trie) (j i) (best nil) (best-end nil))
        (while (and (< j n) (setq node (gethash (aref bytes j) node)))
          (setq j (1+ j))
          (let ((id (gethash :id node))) (when id (setq best id best-end j))))
        (unless best (error "RWKV vocabulary has no token at byte %d" i))
        (push best out)
        (setq i best-end)))
    (nreverse out)))

(defun nl-llm-vocab--spm (v text)
  "Encode normalized SPM TEXT by b13726 score-priority merges."
  (let* ((allow-newline (string-match-p "\r\n" text))
         (text (replace-regexp-in-string "\r\n" "\n\n" text t t))
         (normalized (replace-regexp-in-string " " "▁" text t t))
         (normalized (if (> (length normalized) 0) (concat "▁" normalized) normalized))
         (n (length normalized)) (texts (make-vector n nil))
         (prev (make-vector n nil)) (next (make-vector n nil))
         (alive (make-vector n t)) (heap (make-vector (max 1 (* 3 n)) nil))
         (size 0) (i 0) out)
    (dotimes (k n)
      (aset texts k (char-to-string (aref normalized k)))
      (aset prev k (and (> k 0) (1- k)))
      (aset next k (and (< k (1- n)) (1+ k))))
    (cl-labels
        ((add-pair (left right)
           (when (and left right (aref alive left) (aref alive right))
             (let* ((text (concat (aref texts left) (aref texts right)))
                    (id (nl-llm-vocab--id v text)))
               (when (and (or allow-newline
                              (not (string-match-p "[\r\n]" text)))
                          id (nl-llm-vocab-scores v)
                          (< id (length (nl-llm-vocab-scores v))))
                 (let ((score (aref (nl-llm-vocab-scores v) id)))
                   (let ((item (vector (- score) left right text id)))
                     (setq size (nl-llm-vocab--heap-put heap size item))))))))
         )
      (while (< i (1- n)) (add-pair i (1+ i)) (setq i (1+ i)))
      (while (> size 0)
        (let* ((taken (nl-llm-vocab--heap-take heap size))
               (item (car taken)) (left (aref item 1)) (right (aref item 2)))
          (setq size (cdr taken))
          (when (and (aref alive left) (aref alive right)
                     (eq (aref next left) right)
                     (equal (concat (aref texts left) (aref texts right))
                            (aref item 3)))
            (aset texts left (aref item 3))
            (aset alive right nil)
            (aset next left (aref next right))
            (when (aref next right) (aset prev (aref next right) left))
            (add-pair (aref prev left) left)
            (add-pair left (aref next left))))))
    (setq i 0)
    (while (and (< i n) (aref prev i)) (setq i (1+ i)))
    (while (< i n)
      (let* ((text (aref texts i))
             (id (and (not (member text '("\n" "\r")))
                      (nl-llm-vocab--id v text))))
        (if id (push id out)
          (let ((bytes (nl-llm-vocab--bytes (aref texts i))))
            (dotimes (j (length bytes))
              (let ((byte-id (aref (nl-llm-vocab-byte-ids v) (aref bytes j))))
                (when byte-id (push byte-id out)))))))
      (setq i (or (aref next i) n)))
    (nreverse out)))

(defun nl-llm-vocab--encode-gap (v text)
  "Encode ordinary, nonspecial TEXT for V."
  (if (member (nl-llm-vocab-model v) '("llama" "llama-spm"))
      (nl-llm-vocab--spm v text)
    (if (equal (nl-llm-vocab-model v) "bert")
      (nl-llm-vocab--wpm v text)
    (if (equal (nl-llm-vocab-model v) "rwkv")
        (nl-llm-vocab--rwkv v text)
    (if (equal (nl-llm-vocab-model v) "gemma4")
        (nl-llm-vocab--gemma4 v text)
    (if (equal (nl-llm-vocab-pre v) "falcon")
        (let (out)
          (dolist (chunk (nl-llm-vocab--falcon-chunks text))
            (setq out (nconc out (nl-llm-vocab--bpe v chunk))))
          out)
    (let (out)
    (dolist (chunk (if (member (nl-llm-vocab-pre v)
                               '("deepseek-llm" "deepseek-coder" "starcoder"
                                 "refact" "command-r" "qwen2" "qwen35"
                                 "llama-bpe"))
                       (nl-llm-vocab--num1-chunks
                        text (member (nl-llm-vocab-pre v)
                                     '("deepseek-llm" "deepseek-coder"))
                        (if (equal (nl-llm-vocab-pre v) "llama-bpe") 3 1))
                     (if (equal (nl-llm-vocab-model v) "gpt2")
                         (nl-llm-vocab--gpt2-chunks text)
                       (nl-llm-vocab--word-chunks text))))
      (let ((ids (if (or (member (nl-llm-vocab-model v) '("rwkv" "plamo2" "plamo3"))
                         (member (nl-llm-vocab-pre v)
                                 '("llama3" "llama-v3" "llama-bpe" "falcon3"
                                   "falcon-h1" "midm-2.0" "jina-v5-nano" "lfm2"
                                   "tekken" "pixtral" "tekken-num3" "chameleon"
                                   "nemotron-3.5-embed")))
                     (let ((id (nl-llm-vocab--direct-id v chunk)))
                       (if id (list id) (nl-llm-vocab--bpe v chunk)))
                   (nl-llm-vocab--bpe v chunk))))
        (setq out (nconc out ids))))
    out)))))))

;;;###autoload
(defun nl-llm-vocab-encode (v string &optional add-special parse-special)
  "Encode STRING with V and return a vector of token ids.
ADD-SPECIAL adds model BOS/EOS.  PARSE-SPECIAL recognizes special spellings."
  (let ((i 0) (n (length string)) (out nil) (start 0))
    (when (and add-special (nl-llm-vocab-add-bos v))
      (let ((id (gethash "bos_token_id" (nl-llm-vocab-special-ids v)))) (when id (push id out))))
    (while (< i n)
      (let ((found (and parse-special (nl-llm-vocab--special-at v string i))))
        (if found
            (progn
              (when (> i start) (setq out (nconc out (nl-llm-vocab--encode-gap v (substring string start i)))))
              (setq out (nconc out (list (cdr found))))
              (setq i (car found) start i))
          (setq i (1+ i)))))
    (when (< start n) (setq out (nconc out (nl-llm-vocab--encode-gap v (substring string start n)))))
    (when (and add-special (nl-llm-vocab-add-eos v))
      (let ((id (gethash "eos_token_id" (nl-llm-vocab-special-ids v))))
        (when id (setq out (nconc out (list id))))))
    (when (and add-special (nl-llm-vocab-add-sep v))
      (let ((id (gethash "sep_token_id" (nl-llm-vocab-special-ids v))))
        (when id (setq out (nconc out (list id)))))
      )
    (vconcat out)))

(defun nl-llm-vocab--decode-bytes (v ids keep-special)
  (let ((buf (unibyte-string)))
    (dotimes (i (length ids))
      (let* ((id (aref ids i)) (attr (and (nl-llm-vocab-attrs v) (< id (length (nl-llm-vocab-attrs v)))
                                          (aref (nl-llm-vocab-attrs v) id))))
        (let ((piece (nl-llm-vocab-piece v id)))
          (cond
           ((and attr (memq attr '(2 3 5)))
            (when keep-special (setq buf (concat buf piece))))
           ((and attr (= attr 6))
            (let ((byte (aref (nl-llm-vocab-piece v id) 0)))
              (setq buf (concat buf (unibyte-string byte)))))
           ((nl-llm-vocab-byte-encode v)
            (let ((mapped (decode-coding-string piece 'utf-8 t)))
            (dotimes (j (length mapped))
              (let ((byte (gethash (aref mapped j) (nl-llm-vocab-symbol-bytes v))))
                (when byte (setq buf (concat buf (unibyte-string byte))))))))
           ((member (nl-llm-vocab-model v) '("llama" "llama-spm"))
            (setq buf (concat buf (replace-regexp-in-string "▁" " "
                                                              (decode-coding-string piece 'utf-8 t) t t))))
           (t (setq buf (concat buf piece)))))))
    buf))

;;;###autoload
(defun nl-llm-vocab-decode (v ids &optional keep-special)
  "Decode vector IDS using V.  KEEP-SPECIAL retains special token pieces."
  (decode-coding-string (nl-llm-vocab--decode-bytes v ids keep-special) 'utf-8 t))

;;;###autoload
(defun nl-llm-vocab-stream (v)
  "Return an incremental decoder closure for V.
Call it with an id vector; call with nil once at end to flush pending bytes."
  (let ((pending (unibyte-string)))
    (lambda (&optional ids)
      (let* ((bytes (concat pending (if ids (nl-llm-vocab--decode-bytes v ids nil) "")))
             (n (length bytes)))
        (if (null ids)
            (prog1 (decode-coding-string bytes 'utf-8 t)
              (setq pending (unibyte-string)))
          (let ((cut n) (i (1- n)))
            (while (and (>= i (max 0 (- n 4))) (> cut 0)
                        (>= (aref bytes (1- cut)) 128)
                        (< (aref bytes (1- cut)) 192))
              (setq cut (1- cut)))
            (when (> cut 0)
              (let* ((lead (aref bytes (1- cut)))
                     (need (cond ((< lead 128) 1) ((< lead 224) 2)
                                 ((< lead 240) 3) (t 4))))
                (if (< (- n cut) (1- need))
                    (setq cut (1- cut))
                  (setq cut n))))
            (setq pending (substring bytes cut))
            (decode-coding-string (substring bytes 0 cut) 'utf-8 t)))))))

(provide 'nl-llm-vocab)
;;; nl-llm-vocab.el ends here
