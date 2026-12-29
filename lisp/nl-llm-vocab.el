;;; nl-llm-vocab.el --- GGUF tokenizer runtime  -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
;; Source of truth: llama.cpp tag b13726, src/llama-vocab.cpp.

;;; Code:

(require 'cl-lib)
(require 'nl-llm-unicode-data)
(require 'ucs-normalize)

(defconst nl-llm-vocab--deepseek-llm-letter-ranges
  [#x41 #x5a #x61 #x7a #xb5 #xb5 #xc0 #xd6 #xd8 #xf6 #xf8 #x1ba #x1bc #x1bf
   #x1c4 #x293 #x295 #x2af #x370 #x373 #x376 #x376 #x377 #x377 #x37b #x37d
   #x37f #x37f #x386 #x386 #x388 #x38a #x38c #x38c #x38e #x3a1 #x3a3 #x3f5
   #x3f7 #x481 #x48a #x52f #x531 #x556 #x10a0 #x10c5 #x13a0 #x13f5 #x13f8 #x13fd
   #x1c90 #x1cba #x1cbd #x1cbf #x1d00 #x1d2b #x1d6b #x1d77 #x1d79 #x1d9a
   #x1e00 #x1f15 #x1f18 #x1f1d #x1f20 #x1f45 #x1f48 #x1f4d #x1f50 #x1f57
   #x1f59 #x1f59 #x1f5b #x1f5b #x1f5d #x1f5d #x1f5f #x1f7d #x1f80 #x1fb4
   #x1fb6 #x1fbc #x1fbe #x1fbe #x1fc2 #x1fc4 #x1fc6 #x1fcc #x1fd0 #x1fd3
   #x1fd6 #x1fdb #x1fe0 #x1fec #x1ff2 #x1ff4 #x1ff6 #x1ffc #x2102 #x2102
   #x2107 #x2107 #x210a #x2113 #x2115 #x2115 #x2119 #x211d #x2124 #x2124
   #x2126 #x2126 #x2128 #x2128 #x212a #x212d #x212f #x2134 #x2139 #x2139
   #x213c #x213f #x2145 #x2149 #x214e #x214e #x2183 #x2183 #x2184 #x2184
   #x2c00 #x2c7b #x2c7e #x2ce4 #x2ceb #x2cee #x2cf2 #x2cf2 #x2cf3 #x2cf3
   #xa640 #xa66d #xa680 #xa69b #xa722 #xa76f #xa771 #xa787 #xa78b #xa78e
   #xab70 #xabbf #xfb00 #xfb06 #xfb13 #xfb17 #xff21 #xff3a #xff41 #xff5a
   #x10400 #x1044f #x104b0 #x104d3 #x104d8 #x104fb #x10c80 #x10cb2 #x10cc0 #x10cf2
   #x118a0 #x118df #x1e900 #x1e943])

(defconst nl-llm-vocab--deepseek-llm-punct-ranges
  [#x21 #x2f #x3a #x7e #xff01 #xff0f #xff1a #xff5e #x2018 #x201f #x3000 #x3002])

(cl-defstruct (nl-llm-vocab (:constructor nl-llm-vocab--make))
  model pre pieces scores attrs ids merges byte-ids eog special special-trie special-ids
  trie add-bos add-eos add-sep nfc lowercase strip-accents byte-encode
  byte-symbols symbol-bytes precompiled-charsmap ugm-user-trie special-rstrip
  ugm-add-space ugm-merge-spaces ugm-escape-spaces ugm-space-suffix)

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

(defun nl-llm-vocab--build-special-trie (special)
  "Build a spelling trie from SPECIAL, an equal-tested spelling to ID table."
  (let ((root (make-hash-table :test 'eql)))
    (maphash
     (lambda (text id)
       (let ((node root))
         (dotimes (i (length text))
           (let* ((char (aref text i)) (child (gethash char node)))
             (unless child
               (setq child (make-hash-table :test 'eql))
               (puthash char child node))
             (setq node child)))
         (puthash :id id node)))
     special)
    root))

(defun nl-llm-vocab--build-special-rstrip (model-name special)
  "Build the Phi-3 right-strip token set from MODEL-NAME and SPECIAL."
  (let ((result (make-hash-table :test 'eql)))
    (when (member (downcase (or model-name "")) '("phi3" "phi-3"))
      (maphash
       (lambda (text id)
         (unless (member text '("<unk>" "<s>" "<|endoftext|>"))
           (puthash id t result)))
       special))
    result))

(defun nl-llm-vocab--ascii-whitespace-p (char)
  "Return non-nil when CHAR is whitespace for b13726's C isspace path."
  (memq char '(32 9 10 11 12 13)))

(defun nl-llm-vocab--add-reference-eog (pieces special-ids eog pre)
  "Add b13726 text-defined EOG tokens from PIECES to EOG."
  (let ((spellings '("<|eot_id|>" "<|eot|>" "<|im_end|>" "<|end|>"
                     "<|return|>" "<|call|>" "<|flush|>" "<|calls|>"
                     "<end_of_turn>" "<|endoftext|>" "</s>" "<|eom_id|>"
                     "<EOT>" "_<EOT>" "[EOT]" "[EOS]" "<|end_of_text|>"
                     "<end_of_utterance>" "<eos>" "<turn|>"
                     "<|tool_response>" "<｜end▁of▁sentence｜>"
                     "[e~[" "<|ifm|im_end|>")))
    (dotimes (id (length pieces))
      (when (or (member (aref pieces id) spellings)
                (and (equal pre "flint")
                     (member (aref pieces id) '("<|user|>" "<|observation|>"))))
        (puthash id t eog)))
    (dolist (key '("fim_pad_token_id" "fim_rep_token_id" "fim_sep_token_id"))
      (let ((id (gethash key special-ids)))
        (when id (puthash id t eog))))))

(defun nl-llm-vocab--rwkv-unescape (text)
  "Decode the b13726 RWKV escaped byte spelling TEXT."
  (let* ((raw (nl-llm-vocab--bytes text)) (i 0) (n (length raw)) out)
    (while (< i n)
      (let ((c (aref raw i)))
        (setq i (1+ i))
        (if (/= c ?\\)
            (push c out)
          (if (>= i n)
              (push ?\\ out)
            (let ((e (aref raw i)))
              (setq i (1+ i))
              (cond
               ((= e ?t) (push ?\t out))
               ((= e ?n) (push ?\n out))
               ((= e ?r) (push ?\r out))
               ((and (= e ?x) (<= (+ i 2) n))
                (push (string-to-number (decode-coding-string
                                         (substring raw i (+ i 2)) 'ascii) 16) out)
                (setq i (+ i 2)))
               (t (push e out))))))))
    (apply #'unibyte-string (nreverse out))))

(defun nl-llm-vocab--build-ugm-trie (pieces attrs)
  "Build the UGM trie from normal, user-defined and unused PIECES."
  (let ((root (make-hash-table :test 'eql)) (n (length pieces)))
    (dotimes (id n)
      (when (memq (aref attrs id) '(1 4 5))
        (let ((text (aref pieces id)) (node root))
          (when (stringp text)
            (dotimes (i (length text))
              (let* ((c (aref text i)) (child (gethash c node)))
                (unless child
                  (setq child (make-hash-table :test 'eql))
                  (puthash c child node))
                (setq node child)))
            (puthash :id id node)))))
    root))

(defun nl-llm-vocab--build-ugm-user-trie (pieces attrs)
  "Build UGM's longest-prefix trie for user-defined token PIECES."
  (let ((root (make-hash-table :test 'eql)))
    (dotimes (id (length pieces))
      (when (and (< id (length attrs)) (eql (aref attrs id) 4))
        (let ((text (aref pieces id)) (node root))
          (when (stringp text)
            (dotimes (i (length text))
              (let* ((c (aref text i)) (child (gethash c node)))
                (unless child
                  (setq child (make-hash-table :test 'eql))
                  (puthash c child node))
                (setq node child)))
            (puthash :id id node)))))
    root))

(defun nl-llm-vocab--ugm-u32 (bytes at)
  "Read a little-endian uint32 from unibyte BYTES at AT."
  (+ (aref bytes at) (ash (aref bytes (+ at 1)) 8)
     (ash (aref bytes (+ at 2)) 16) (ash (aref bytes (+ at 3)) 24)))

(defun nl-llm-vocab--ugm-user-prefix (v text pos)
  "Return the longest user-defined token end in TEXT at POS, or nil."
  (let ((node (nl-llm-vocab-ugm-user-trie v)) (i pos) best)
    (while (and node (< i (length text))
                (setq node (gethash (aref text i) node)))
      (setq i (1+ i))
      (when (gethash :id node) (setq best i)))
    best))

(defun nl-llm-vocab--ugm-map-prefix (v bytes pos)
  "Return charsmap replacement and consumed bytes at POS, or nil."
  (let* ((map (nl-llm-vocab-precompiled-charsmap v))
         (blob-size (and (vectorp map) (>= (length map) 4)
                         (nl-llm-vocab--ugm-u32 map 0)))
         (array-size (/ (or blob-size 0) 4))
         (blob-end (+ 4 (or blob-size 0)))
         (i pos) (node nil) best-length best-offset)
    (when (and (> array-size 0) (= (% blob-size 4) 0)
               (<= blob-end (length map)))
      (cl-labels
          ((word (index)
             (when (and (<= 0 index) (< index array-size))
               (nl-llm-vocab--ugm-u32 map (+ 4 (* index 4)))))
           (base (packed)
             (logand #xffffffff
                     (ash (ash packed -10)
                          (if (/= 0 (logand packed #x200)) 8 0)))))
        (setq node (base (word 0)))
        (while (and (< i (length bytes)) (/= 0 (aref bytes i)))
          (let* ((byte (aref bytes i)) (index (logxor node byte))
                 (packed (word index)))
            (if (or (null packed) (/= (logand packed #x800000ff) byte))
                (setq i (length bytes))
              (when (/= 0 (logand packed #x100))
                (setq best-length (1+ (- i pos))))
              (setq node (logxor index (base packed)))
              (when (/= 0 (logand packed #x100))
                (let ((leaf (word node)))
                  (when leaf (setq best-offset (logand leaf #x7fffffff)))))
              (setq i (1+ i)))))
        (when (and best-length best-offset)
          (let ((start (+ blob-end best-offset)) (end (+ blob-end best-offset)))
            (while (and (< end (length map)) (/= 0 (aref map end)))
              (setq end (1+ end)))
            (when (< end (length map))
              (cons (decode-coding-string
                     (apply #'unibyte-string
                            (append (cl-subseq map start end) nil)) 'utf-8 t)
                    best-length))))))))

(defun nl-llm-vocab--build-plamo-trie (pieces attrs)
  "Build a PLaMo suffix matcher from non-byte PIECES."
  (let ((root (make-hash-table :test 'eql)) (n (length pieces)))
    (dotimes (id n)
      (unless (eql (aref attrs id) 6)
        (let ((text (aref pieces id)) (node root))
          (when (stringp text)
            (dotimes (i (length text))
              (let* ((c (aref text i)) (child (gethash c node)))
                (unless child
                  (setq child (make-hash-table :test 'eql))
                  (puthash c child node))
                (setq node child)))
            (puthash :id id node)))))
    root))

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
         (model-name (funcall getter "general.name"))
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
      (when (vectorp attrs)
        (dotimes (i (length attrs))
          (when (eql (aref attrs i) 2)
            (puthash "unk_token_id" i special-ids))))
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
      (nl-llm-vocab--add-reference-eog pieces special-ids eog pre)
      (let ((eos (gethash "eos_token_id" special-ids)))
        (when eos (puthash eos t eog)))
      (nl-llm-vocab--make
       :model model :pre pre :pieces pieces :scores scores :attrs attrs
       :ids ids :merges merges :byte-ids byte-ids :eog eog :special special
       :special-trie (nl-llm-vocab--build-special-trie special)
       :special-rstrip (nl-llm-vocab--build-special-rstrip model-name special)
       :special-ids special-ids
       :trie (cond ((equal model "bert") (nl-llm-vocab--build-trie pieces))
                   ((equal model "t5") (nl-llm-vocab--build-ugm-trie pieces attrs))
                   ((member model '("plamo2" "plamo3"))
                    (nl-llm-vocab--build-plamo-trie pieces attrs))
                   ((equal model "rwkv") (nl-llm-vocab--build-rwkv-trie pieces)))
       :byte-encode byte-encode :byte-symbols byte-symbols :symbol-bytes symbol-bytes
       :precompiled-charsmap (nl-llm-vocab--get getter "precompiled_charsmap")
       :ugm-user-trie (and (equal model "t5")
                           (nl-llm-vocab--build-ugm-user-trie pieces attrs))
       :ugm-add-space (nl-llm-vocab--bool getter "add_prefix")
       :ugm-merge-spaces (nl-llm-vocab--bool getter "remove_extra_whitespaces")
       :ugm-escape-spaces (nl-llm-vocab--bool-default getter "escape_whitespaces" t)
       :ugm-space-suffix (nl-llm-vocab--bool getter "treat_whitespace_as_suffix")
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
  (let ((node (nl-llm-vocab-special-trie v)) (i pos) (n (length text)) best)
    (while (and node (< i n) (setq node (gethash (aref text i) node)))
      (setq i (1+ i))
      (let ((id (gethash :id node)))
        (when id (setq best (cons i id)))))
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

(defun nl-llm-vocab--gpt2-chunks (text &optional no-contractions)
  "Split TEXT with GPT-2 rules from b13726; NO-CONTRACTIONS disables contractions."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let* ((start i) (c (aref text i))
             (contraction
              (and (not no-contractions) (= c ?') (< (1+ i) n)
                   (let ((rest (substring text (1+ i))) found)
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

(defun nl-llm-vocab--range-vector-p (codepoint ranges)
  "Return non-nil when CODEPOINT belongs to sorted endpoint vector RANGES."
  (let ((lo 0) (hi (/ (length ranges) 2)) found)
    (while (and (< lo hi) (not found))
      (let* ((mid (/ (+ lo hi) 2)) (start (aref ranges (* 2 mid)))
             (end (aref ranges (1+ (* 2 mid)))))
        (cond ((< codepoint start) (setq hi mid))
              ((> codepoint end) (setq lo (1+ mid)))
              (t (setq found t)))))
    found))

(defun nl-llm-vocab--default-bpe-chunks (text)
  "Split default BPE input with the b13726 fallback regex order."
  (let ((i 0) (n (length text)) (start 0) out)
    (while (< i n)
      (if (nl-llm-unicode-digit-p (aref text i))
          (progn
            (when (< start i)
              (setq out (nconc out (nl-llm-vocab--gpt2-chunks
                                    (substring text start i) t))))
            (let ((end i))
              (while (and (< i n) (nl-llm-unicode-digit-p (aref text i)))
                (setq i (1+ i)))
              (while (< end i)
                (let ((limit (min i (+ end 3))))
                  (setq out (nconc out (list (substring text end limit))))
                  (setq end limit))))
            (setq start i))
        (if (or (nl-llm-unicode-punct-p (aref text i))
              (memq (aref text i) '(?$ ?+ ?< ?> ?= ?^ ?~ ?|)))
          (progn
            (when (< start i)
              (setq out (nconc out (nl-llm-vocab--gpt2-chunks
                                    (substring text start i) t))))
            (setq start i)
            (while (and (< i n)
                        (or (nl-llm-unicode-punct-p (aref text i))
                            (memq (aref text i) '(?$ ?+ ?< ?> ?= ?^ ?~ ?|))))
              (setq i (1+ i)))
            (setq out (nconc out (list (substring text start i))))
            (setq start i))
        (setq i (1+ i)))))
    (when (< start n)
      (setq out (nconc out (nl-llm-vocab--gpt2-chunks (substring text start n) t))))
    out))

(defun nl-llm-vocab--qwen-chunks (text &optional marks)
  "Split Qwen input with the b13726 Unicode callback rules."
  (let ((i 0) (n (length text)) (start 0) out)
    (cl-labels ((letter (c) (or (nl-llm-unicode-letter-p c)
                                 (and marks (nl-llm-unicode-mark-p c))))
                (number (c) (nl-llm-unicode-digit-p c))
                (space (c) (nl-llm-unicode-space-p c))
                (emit (end) (when (> end start)
                              (push (substring text start end) out)
                              (setq start end))))
      (while (< i n)
        (let* ((c (aref text i)) (next (and (< (1+ i) n) (aref text (1+ i)))))
          (cond
           ((and (= c ?') next
                 (member (downcase (char-to-string next)) '("s" "t" "m" "d")))
            (setq i (+ i 2)) (emit i))
           ((and (= c ?') (< (+ i 2) n)
                 (member (downcase (substring text (1+ i) (+ i 3))) '("re" "ve" "ll")))
            (setq i (+ i 3)) (emit i))
           ((and (/= c ?\n) (/= c ?\r) (not (number c))
                 (or (letter c) (and next (letter next))))
            (unless (letter c) (setq i (1+ i)))
            (while (and (< i n) (letter (aref text i))) (setq i (1+ i)))
            (emit i))
           ((number c) (setq i (1+ i)) (emit i))
           ((let ((j (if (and (= c ?\s) next) (1+ i) i)))
              (and (< j n) (not (space (aref text j)))
                   (not (letter (aref text j))) (not (number (aref text j)))))
            (when (= c ?\s) (setq i (1+ i)))
            (while (and (< i n) (not (space (aref text i)))
                        (not (letter (aref text i))) (not (number (aref text i))))
              (setq i (1+ i)))
            (while (and (< i n) (or (= (aref text i) ?\n) (= (aref text i) ?\r)))
              (setq i (1+ i)))
            (emit i))
           (t
            (let ((j i) last-newline)
              (while (and (< j n) (space (aref text j)))
                (when (or (= (aref text j) ?\n) (= (aref text j) ?\r))
                  (setq last-newline (1+ j)))
                (setq j (1+ j)))
              (cond (last-newline (setq i last-newline))
                    ((> j i) (setq i (if (and (> (- j i) 1) (< j n)) (1- j) j)))
                    (t (setq i (1+ i))))
              (emit i))))))
    (nreverse out))))

(defun nl-llm-vocab--llama3-chunks (text)
  "Split llama3-no-contractions input with the b13726 callback rules."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let* ((start i) (c (aref text i))
             (next (and (< (1+ i) n) (aref text (1+ i)))))
        (cond
         ((and (/= c ?\r) (/= c ?\n) (not (nl-llm-unicode-digit-p c))
               (or (nl-llm-unicode-letter-p c)
                   (and next (nl-llm-unicode-letter-p next))))
          (unless (nl-llm-unicode-letter-p c) (setq i (1+ i)))
          (while (and (< i n) (nl-llm-unicode-letter-p (aref text i)))
            (setq i (1+ i)))
          (push (substring text start i) out))
         ((nl-llm-unicode-digit-p c)
          (while (and (< i n) (nl-llm-unicode-digit-p (aref text i)))
            (setq i (1+ i)))
          (let ((end start))
            (while (< end i)
              (let ((limit (min i (+ end 3))))
                (push (substring text end limit) out)
                (setq end limit)))))
         ((let ((j (if (and (= c ?\s) next) (1+ i) i)))
            (and (< j n) (not (nl-llm-unicode-space-p (aref text j)))
                 (not (nl-llm-unicode-letter-p (aref text j)))
                 (not (nl-llm-unicode-digit-p (aref text j)))))
          (when (= c ?\s) (setq i (1+ i)))
          (while (and (< i n) (not (nl-llm-unicode-space-p (aref text i)))
                      (not (nl-llm-unicode-letter-p (aref text i)))
                      (not (nl-llm-unicode-digit-p (aref text i))))
            (setq i (1+ i)))
          (while (and (< i n) (or (= (aref text i) ?\n) (= (aref text i) ?\r)))
            (setq i (1+ i)))
          (push (substring text start i) out))
         (t
          (let ((j i) last-newline)
            (while (and (< j n) (nl-llm-unicode-space-p (aref text j)))
              (when (or (= (aref text j) ?\n) (= (aref text j) ?\r))
                (setq last-newline (1+ j)))
              (setq j (1+ j)))
            (cond (last-newline (setq i last-newline))
                  ((> j i) (setq i (if (and (> (- j i) 1) (< j n)) (1- j) j)))
                  (t (setq i (1+ i))))
            (push (substring text start i) out))))))
    (nreverse out)))

(defun nl-llm-vocab--falcon-chunks (text)
  "Split TEXT with Falcon's punctuation, GPT-2, then three-digit regexes."
  (let ((i 0) (n (length text)) regions out)
    (cl-labels
        ((punctuation (c)
           (or (nl-llm-unicode-punct-p c)
               (and (memq c '(?$ ?+ ?< ?> ?= ?^ ?~ ?| ?`)) t)))
         (split-three-digits (chunk)
           (let ((j 0) (start 0) (end (length chunk)) pieces)
             (while (< j end)
               (if (and (<= ?0 (aref chunk j)) (<= (aref chunk j) ?9))
                   (let ((run j))
                     (while (and (< j end) (<= ?0 (aref chunk j))
                                 (<= (aref chunk j) ?9))
                       (setq j (1+ j)))
                     (when (< start run)
                       (push (substring chunk start run) pieces))
                     (while (>= (- j run) 3)
                       (push (substring chunk run (+ run 3)) pieces)
                       (setq run (+ run 3)))
                     (when (< run j) (push (substring chunk run j) pieces))
                     (setq start j))
                 (setq j (1+ j))))
             (when (< start end) (push (substring chunk start end) pieces))
             (nreverse pieces))))
      ;; The first regex isolates punctuation runs and their intervening gaps.
      (while (< i n)
        (let* ((start i) (kind (punctuation (aref text i))))
          (setq i (1+ i))
          (while (and (< i n) (eq kind (punctuation (aref text i))))
            (setq i (1+ i)))
          (push (substring text start i) regions)))
      (dolist (region (nreverse regions))
        ;; Each following regex splits the pieces produced by its predecessor.
        (dolist (chunk (nl-llm-vocab--gpt2-chunks region))
          (setq out (nconc out (split-three-digits chunk)))))
      out)))

(defun nl-llm-vocab--deepseek-coder-chunks (text)
  "Split TEXT with the ordered DeepSeek Coder callbacks from b13726."
  (cl-labels
      ((cjk (c) (or (and (<= #x0800 c) (<= c #x4e00))
                    (and (<= #x4e00 c) (<= c #x9fa5))
                    (and (<= #xac00 c) (<= c #xd7ff))))
       (split-by (chunks matcher)
         (let (out)
           (dolist (chunk chunks)
             (let ((i 0) (start 0) (n (length chunk)))
               (while (< i n)
                 (let ((end (funcall matcher chunk i)))
                   (if end
                       (progn
                         (when (< start i) (push (substring chunk start i) out))
                         (push (substring chunk i end) out)
                         (setq i end start end))
                     (setq i (1+ i)))))
               (when (< start n) (push (substring chunk start n) out))))
           (nreverse out)))
       (run (chunk pos predicate optional-space)
         (let ((start pos) (n (length chunk)))
           (when (and optional-space (< start n)
                      (nl-llm-unicode-space-p (aref chunk start)))
             (setq start (1+ start)))
           (when (and (< start n) (funcall predicate (aref chunk start)))
             (setq start (1+ start))
             (while (and (< start n) (funcall predicate (aref chunk start)))
               (setq start (1+ start)))
             start))))
    (let ((chunks (list text)))
      (setq chunks
            (split-by chunks
                      (lambda (chunk pos)
                        (and (memq (aref chunk pos) '(?\r ?\n)) (1+ pos)))))
      (setq chunks
            (split-by chunks
                      (lambda (chunk pos)
                        (run chunk pos #'nl-llm-unicode-letter-p t))))
      (setq chunks
            (split-by chunks
                      (lambda (chunk pos)
                        (run chunk pos #'nl-llm-unicode-punct-p t))))
      (setq chunks
            (split-by chunks
                      (lambda (chunk pos) (run chunk pos #'cjk nil))))
      (split-by chunks
                (lambda (chunk pos)
                  (and (nl-llm-unicode-digit-p (aref chunk pos)) (1+ pos)))))))

(defun nl-llm-vocab--deepseek-llm-chunks (text)
  "Split TEXT with DeepSeek LLM's b13726 regex callback sequence."
  (cl-labels
      ((cjk (c) (or (and (<= #x0800 c) (<= c #x4e00))
                    (and (<= #x4e00 c) (<= c #x9fa5))
                    (and (<= #xac00 c) (<= c #xd7ff))))
       (split-by (chunks matcher)
         (let (out)
           (dolist (chunk chunks)
             (let ((i 0) (start 0) (n (length chunk)))
               (while (< i n)
                 (let ((end (funcall matcher chunk i)))
                   (if end
                       (progn
                         (when (< start i) (push (substring chunk start i) out))
                         (push (substring chunk i end) out)
                         (setq i end start end))
                     (setq i (1+ i)))))
               (when (< start n) (push (substring chunk start n) out))))
           (nreverse out)))
       (run (chunk pos predicate optional-space)
         (let ((start pos) (n (length chunk)))
           (when (and optional-space (< start n)
                      (nl-llm-unicode-space-p (aref chunk start)))
             (setq start (1+ start)))
           (when (and (< start n) (funcall predicate (aref chunk start)))
             (setq start (1+ start))
             (while (and (< start n) (funcall predicate (aref chunk start)))
               (setq start (1+ start)))
             start))))
    (let ((chunks (list text)))
      (setq chunks
            (split-by chunks
                      (lambda (chunk pos)
                        (and (memq (aref chunk pos) '(?\r ?\n)) (1+ pos)))))
      (setq chunks
            (split-by
             chunks
             (lambda (chunk pos)
               (run chunk pos
                    (lambda (c) (nl-llm-vocab--range-vector-p
                                 c nl-llm-vocab--deepseek-llm-letter-ranges)) t))))
      (setq chunks
            (split-by
             chunks
             (lambda (chunk pos)
               (run chunk pos
                    (lambda (c) (nl-llm-vocab--range-vector-p
                                 c nl-llm-vocab--deepseek-llm-punct-ranges)) t))))
      (setq chunks
            (split-by
             chunks
             (lambda (chunk pos)
               (when (and (nl-llm-unicode-space-p (aref chunk pos))
                          (cl-every #'nl-llm-unicode-space-p
                                    (substring chunk pos)))
                 (length chunk)))))
      (setq chunks
            (split-by chunks (lambda (chunk pos) (run chunk pos #'cjk nil))))
      (split-by chunks
                (lambda (chunk pos)
                  (and (nl-llm-unicode-digit-p (aref chunk pos)) (1+ pos)))))))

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
              (let ((byte-id
                     (if (nl-llm-vocab-byte-encode v)
                         (aref (nl-llm-vocab-byte-ids v) (aref b j))
                       (nl-llm-vocab--id
                        v (format "<0x%02X>" (aref b j))))))
                ;; b13726 skips bytes absent from the model's fallback table.
                (when byte-id (push byte-id out))))))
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
             (chars (list (if strip (nl-llm-unicode-nfd-cpt original) original))))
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

(defun nl-llm-vocab--plamo-cpts (v cpts)
  "Score-segment PLaMo code points CPTS with V and byte fallback."
  (let* ((n (length cpts))
         (costs (make-vector (1+ n) (ash 1 60)))
         (starts (make-vector (1+ n) nil))
         (tokens (make-vector (1+ n) -1))
         (scores (nl-llm-vocab-scores v))
         (i (1- n)))
    (aset costs n 0)
    (while (>= i 0)
      (let ((node (nl-llm-vocab-trie v)) (j i))
        (while (and (< j n) (setq node (gethash (aref cpts j) node)))
          (setq j (1+ j))
          (let ((id (gethash :id node)))
            (when (and id (numberp (aref scores id)))
              (let* ((weight (round (* 10000.0 (aref scores id))))
                     (candidate (- (aref costs j) weight)))
                (when (or (< candidate (aref costs i))
                          (and (= candidate (aref costs i))
                               (or (null (aref starts i)) (> j (aref starts i)))))
                  (aset costs i candidate)
                  (aset starts i j)
                  (aset tokens i id)))))) )
      (let ((candidate (+ (aref costs (1+ i)) 10000000)))
        (when (< candidate (aref costs i))
          (aset costs i candidate)
          (aset starts i (1+ i))
          (aset tokens i -1)))
      (setq i (1- i)))
    (setq i 0)
    (let (out)
      (while (< i n)
        (let ((end (aref starts i)) (id (aref tokens i)))
          (unless (and end (> end i))
            (error "PLaMo has no path at character %d" i))
          (if (>= id 0)
              (push id out)
            (let ((bytes (nl-llm-vocab--bytes (char-to-string (aref cpts i)))))
              (dotimes (j (length bytes))
                (let ((byte-id (aref (nl-llm-vocab-byte-ids v) (aref bytes j))))
                  (unless byte-id
                    (error "PLaMo byte fallback lacks byte %02x" (aref bytes j)))
                  (push byte-id out)))))
          (setq i end)))
      (nreverse out))))

(defun nl-llm-vocab--plamo3-segments (text)
  "Split PLaMo 3 TEXT at its reference chat and repetition boundaries."
  (let* ((cpts (vconcat (string-to-list text)))
         (n (length cpts))
         (cut (make-vector (1+ n) nil))
         (prefix (vconcat (string-to-list "<|plamo:")) )
         (prefix-len 8)
         (i 0) (start 0) out)
    (while (<= (+ i prefix-len) n)
      (let ((same t) (k 0))
        (while (and same (< k prefix-len))
          (unless (= (aref cpts (+ i k)) (aref prefix k))
            (setq same nil))
          (setq k (1+ k)))
        (if same
            (let ((j (+ i prefix-len)))
              (while (and (< j n) (< (- j (+ i prefix-len)) 64)
                          (/= (aref cpts j) ?|)
                          (or (< (aref cpts j) #x1c) (> (aref cpts j) #x1f))
                          (not (nl-llm-unicode-space-p (aref cpts j))))
                (setq j (1+ j)))
              (if (and (< (1+ j) n) (= (aref cpts j) ?|)
                       (= (aref cpts (1+ j)) ?>))
                  (progn
                    (aset cut i t)
                    (aset cut (+ j 2) t)
                    (setq i (+ j 2)))
                (setq i (1+ i))))
          (setq i (1+ i)))))
    (setq i 0)
    (while (< i n)
      (let ((c (aref cpts i)) (end (1+ i)))
        (while (and (< end n) (= (aref cpts end) c) (not (aref cut end)))
          (setq end (1+ end)))
        (when (or (and (/= c ?\n) (>= (- end i) 4))
                  (and (= c ?\s) (>= (- end i) 2)))
          (aset cut i t)
          (aset cut end t))
        (setq i end)))
    (setq i 0)
    (while (<= i n)
      (let ((boundary (and (< i n) (= (aref cpts i) #xee00))))
        (when (or (= i n) (aref cut i) boundary)
          (when (< start i)
            (push (substring text start i) out))
          (setq start (+ i (if boundary 1 0))))
        (setq i (1+ i))))
    (nreverse out)))

(defun nl-llm-vocab--plamo (v text)
  "Encode TEXT with PLaMo2 or PLaMo3 scoring and segmentation."
  (let ((model (nl-llm-vocab-model v)))
    (if (equal model "plamo2")
        (nl-llm-vocab--plamo-cpts
         v (vconcat (string-to-list
                     (if (and (> (length text) 0) (= (aref text 0) #xfeff))
                         (substring text 1) text))))
      (let (out)
        (dolist (segment (nl-llm-vocab--plamo3-segments text))
          (setq out (nconc out
                           (nl-llm-vocab--plamo-cpts
                            v (vconcat (string-to-list segment))))) )
        out))))

(defun nl-llm-vocab--ugm-normalize (v text)
  "Apply b13726 UGM charsmap and whitespace normalization to TEXT."
  (let* ((input (if (nl-llm-vocab-nfc v) (ucs-normalize-NFC-string text) text))
         (bytes (nl-llm-vocab--bytes input)) (i 0) (char-pos 0)
         (n (length bytes)) mapped-parts)
    (while (< i n)
      (let* ((user-end (nl-llm-vocab--ugm-user-prefix v input char-pos))
             (mapped (unless user-end (nl-llm-vocab--ugm-map-prefix v bytes i)))
             (first (aref bytes i))
             (count (if user-end
                        (length (nl-llm-vocab--bytes
                                 (substring input char-pos user-end)))
                      (if mapped (cdr mapped)
                        (cond ((< first #x80) 1) ((< first #xe0) 2)
                              ((< first #xf0) 3) (t 4)))))
             (piece (if user-end (substring input char-pos user-end)
                      (if mapped (car mapped)
                        (decode-coding-string (substring bytes i (+ i count)) 'utf-8 t)))))
        (push piece mapped-parts)
        (setq char-pos (+ char-pos (if user-end (- user-end char-pos)
                                    (length (decode-coding-string
                                             (substring bytes i (+ i count)) 'utf-8 t)))))
        (setq i (+ i count))))
    (let* ((mapped-text (apply #'concat (nreverse mapped-parts)))
           (space (if (nl-llm-vocab-ugm-escape-spaces v) "▁" " "))
           (prepend (and (nl-llm-vocab-ugm-add-space v)
                         (not (nl-llm-vocab-ugm-space-suffix v))))
           (append (and (nl-llm-vocab-ugm-add-space v)
                        (nl-llm-vocab-ugm-space-suffix v)))
           (merge (nl-llm-vocab-ugm-merge-spaces v))
           (processing nil) (space-prepended nil) (out "") (j 0))
      (while (< j (length mapped-text))
        (let ((c (aref mapped-text j)))
          (if (= c ?\s)
              (progn
                (setq processing nil)
                (unless merge (setq out (concat out space))))
            (when (and (not processing) (or (and prepend (not space-prepended)) merge))
              (setq out (concat out space) space-prepended t))
            (setq processing t out (concat out (char-to-string c)))))
        (setq j (1+ j)))
      (when append (setq out (concat out space)))
      out)))

(defun nl-llm-vocab--ugm (v text)
  "Encode normalized TEXT using UGM score-priority Viterbi segmentation."
  (let* ((text (nl-llm-vocab--ugm-normalize v text))
         (n (length text))
         (scores (make-vector (1+ n) most-negative-fixnum))
         (starts (make-vector (1+ n) nil))
         (tokens (make-vector (1+ n) nil))
         (unknown (gethash "unk_token_id" (nl-llm-vocab-special-ids v)))
         (minimum nil) (i 0))
    (dotimes (id (length (nl-llm-vocab-scores v)))
      (when (and (eql (aref (nl-llm-vocab-attrs v) id) 1)
                 (or (null minimum) (< (aref (nl-llm-vocab-scores v) id) minimum)))
        (setq minimum (aref (nl-llm-vocab-scores v) id))))
    (aset scores 0 0.0)
    (while (< i n)
      (when (not (eql (aref scores i) most-negative-fixnum))
        (let ((node (nl-llm-vocab-trie v)) (j i))
          (while (and (< j n) (setq node (gethash (aref text j) node)))
            (setq j (1+ j))
            (let ((id (gethash :id node)))
              (when id
                (let* ((attrs (aref (nl-llm-vocab-attrs v) id))
                       (weight (if (= attrs 4) 0.0 (aref (nl-llm-vocab-scores v) id)))
                       (candidate (+ (aref scores i) weight)))
                  (when (> candidate (aref scores j))
                    (aset scores j candidate)
                    (aset starts j i)
                    (aset tokens j id)))))))
        (let ((j (1+ i))
              (candidate (+ (aref scores i) (if minimum (- minimum 10.0) -100.0))))
          (when (and unknown (> candidate (aref scores j)))
            (aset scores j candidate)
            (aset starts j i)
            (aset tokens j unknown))))
      (setq i (1+ i)))
    (let ((pos n) out)
      (while (> pos 0)
        (let ((id (aref tokens pos)) (start (aref starts pos)))
          (unless (and id start) (error "UGM has no path at character %d" pos))
          (push id out)
          (setq pos start)))
      out)))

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
         (trie (nl-llm-vocab-trie v))
         (unknown (gethash "unk_token_id" (nl-llm-vocab-special-ids v)))
         (i 0) out)
    (while (< i n)
      (let ((node trie) (j i) (best nil) (best-end nil))
        (while (and (< j n) (setq node (gethash (aref bytes j) node)))
          (setq j (1+ j))
          (let ((id (gethash :id node))) (when id (setq best id best-end j))))
        (unless best
          (unless unknown (error "RWKV vocabulary has no token at byte %d" i))
          (setq best unknown best-end (1+ i)))
        (push best out)
        (setq i best-end)))
    (nreverse out)))

(defun nl-llm-vocab--spm (v text)
  "Encode normalized SPM TEXT by b13726 score-priority merges."
  (let* ((newline-id (nl-llm-vocab--id v "\n"))
         (newline-score (and newline-id (< newline-id (length (nl-llm-vocab-scores v)))
                             (aref (nl-llm-vocab-scores v) newline-id)))
         (allow-newline (and (string-match-p "\r\n" text)
                             (or (null newline-score) (< newline-score -1000))))
         (text (if allow-newline
                   (replace-regexp-in-string "\r\n" "\n\n" text t t)
                 text))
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
             (raw-newline
              (cond ((member text '("\n" "\r")) text)
                    ((equal text (aref (nl-llm-vocab-byte-symbols v) #x0a)) "\n")
                    ((equal text (aref (nl-llm-vocab-byte-symbols v) #x0d)) "\r")))
             (raw-id (and raw-newline (nl-llm-vocab--id v raw-newline)))
             (raw-type (and raw-id (< raw-id (length (nl-llm-vocab-attrs v)))
                            (aref (nl-llm-vocab-attrs v) raw-id)))
             (id (or (and raw-id (eql raw-type 1)
                          (> (aref (nl-llm-vocab-scores v) raw-id) -1000) raw-id)
                     (and (not raw-newline) (nl-llm-vocab--id v text)))))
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
    (if (equal (nl-llm-vocab-model v) "t5")
      (nl-llm-vocab--ugm v text)
    (if (member (nl-llm-vocab-model v) '("plamo2" "plamo3"))
      (nl-llm-vocab--plamo v text)
    (if (equal (nl-llm-vocab-model v) "rwkv")
        (nl-llm-vocab--rwkv v text)
    (if (equal (nl-llm-vocab-model v) "gemma4")
        (nl-llm-vocab--gemma4 v text)
    (if (equal (nl-llm-vocab-pre v) "falcon")
        (let (out)
          (dolist (chunk (nl-llm-vocab--falcon-chunks text))
            (setq out (nconc out (nl-llm-vocab--bpe v chunk))))
          out)
    (if (equal (nl-llm-vocab-pre v) "llama-bpe")
        (let (out)
          (dolist (chunk (nl-llm-vocab--llama3-chunks text))
            (let ((id (nl-llm-vocab--direct-id v chunk)))
              (setq out (nconc out (if id (list id) (nl-llm-vocab--bpe v chunk))))))
          out)
    (if (member (nl-llm-vocab-pre v) '("qwen2" "qwen35"))
        (let (out)
          (dolist (chunk (nl-llm-vocab--qwen-chunks
                          text (equal (nl-llm-vocab-pre v) "qwen35")))
            (setq out (nconc out (nl-llm-vocab--bpe v chunk))))
          out)
    (let (out)
    (dolist (chunk
             (cond
              ((equal (nl-llm-vocab-pre v) "deepseek-coder")
               (nl-llm-vocab--deepseek-coder-chunks text))
              ((equal (nl-llm-vocab-pre v) "deepseek-llm")
               (nl-llm-vocab--deepseek-llm-chunks text))
              ((member (nl-llm-vocab-pre v)
                       '("starcoder" "refact" "command-r"
                         "qwen2" "qwen35" "llama-bpe"))
               (nl-llm-vocab--num1-chunks
                text nil (if (equal (nl-llm-vocab-pre v) "llama-bpe") 3 1)))
              ((equal (nl-llm-vocab-model v) "gpt2")
               (if (equal (nl-llm-vocab-pre v) "default")
                   (nl-llm-vocab--default-bpe-chunks text)
                 (nl-llm-vocab--gpt2-chunks text)))
              (t (nl-llm-vocab--word-chunks text))))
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
    out)))))))))))

;;;###autoload
(defun nl-llm-vocab-encode (v string &optional add-special parse-special)
  "Encode STRING with V and return a vector of token ids.
ADD-SPECIAL adds model BOS/EOS.  PARSE-SPECIAL recognizes special spellings."
  (let ((i 0) (n (length string)) (out nil) (start 0))
    (when (and add-special (nl-llm-vocab-add-bos v))
      (let ((id (gethash "bos_token_id" (nl-llm-vocab-special-ids v)))) (when id (push id out))))
    (while (< i n)
      (let* ((candidate (nl-llm-vocab--special-at v string i))
             (candidate-id (cdr-safe candidate))
             (attrs (nl-llm-vocab-attrs v))
             (user-defined (and candidate-id attrs (< candidate-id (length attrs))
                                (eql (aref attrs candidate-id) 4)
                                (not (gethash candidate-id (nl-llm-vocab-eog v)))))
             (found (and (or parse-special user-defined) candidate)))
        (if found
            (progn
              (let* ((end (car found)) (id (cdr found))
                     (rstrip (gethash id (nl-llm-vocab-special-rstrip v))))
                (when (> i start)
                  (setq out (nconc out (nl-llm-vocab--encode-gap
                                        v (substring string start i)))))
                (setq out (nconc out (list id)) i end)
                (when rstrip
                  (while (and (< i n)
                              (nl-llm-vocab--ascii-whitespace-p (aref string i)))
                    (setq i (1+ i))))
                (setq start i)))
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
