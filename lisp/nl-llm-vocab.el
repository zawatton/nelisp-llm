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
  [#x21 #x2f #x3a #x7e #x2018 #x201f #x3000 #x3002
   #xff01 #xff0f #xff1a #xff5e])

(defconst nl-llm-vocab--ugm-invalid-marker #xf0000
  "Private marker used to preserve invalid UTF-8 bytes for UGM normalization.")

(cl-defstruct (nl-llm-vocab (:constructor nl-llm-vocab--make))
  model pre pieces scores attrs ids merges pair-ranks byte-ids eog special special-trie special-ids
  attr-bits trie add-bos add-eos add-sep special-order add-space-prefix remove-extra-whitespaces clean-spaces
  ignore-merges metaspace-prepend-scheme special-lstrip nfc lowercase strip-accents byte-encode
  byte-symbols symbol-bytes precompiled-charsmap ugm-user-trie special-rstrip
  ugm-add-space ugm-merge-spaces ugm-escape-spaces ugm-space-suffix
  escape-whitespaces)

(defun nl-llm-vocab--token-type-bits (type)
  "Translate GGUF token TYPE to b13726 token attribute bits."
  (pcase type (1 1) (2 2) (3 4) (4 8) (5 16) (6 32) (_ 0)))

(defun nl-llm-vocab--special-id-table (getter model count ids)
  "Load b13726 default and metadata special IDs for MODEL and token COUNT.
IDS maps token spellings to IDs."
  (let ((result (make-hash-table :test 'equal)) defaults)
    (setq defaults
          (cond ((equal model "llama")
                 '(("bos_token_id" . 1) ("eos_token_id" . 2) ("unk_token_id" . 0)))
                ((equal model "bert")
                 '(("bos_token_id" . 101) ("unk_token_id" . 100)
                   ("sep_token_id" . 102) ("pad_token_id" . 0)
                   ("mask_token_id" . 103)))
                ((member model '("gpt2" "hybriddna" "whitespace"))
                 '(("bos_token_id" . 11) ("eos_token_id" . 11)))
                ((equal model "t5")
                 '(("eos_token_id" . 1) ("unk_token_id" . 2) ("pad_token_id" . 0)))
                ((member model '("plamo2" "plamo3"))
                 '(("bos_token_id" . 1) ("eos_token_id" . 2)
                   ("unk_token_id" . 0) ("pad_token_id" . 3)))))
    (dolist (entry defaults)
      (when (< (cdr entry) count) (puthash (car entry) (cdr entry) result)))
    ;; Metadata overrides are applied after tokenizer-model defaults in load.
    (dolist (entry '(("tokenizer.ggml.bos_token_id" . "bos_token_id")
                     ("tokenizer.ggml.eos_token_id" . "eos_token_id")
                     ("tokenizer.ggml.eot_token_id" . "eot_token_id")
                     ("tokenizer.ggml.eom_token_id" . "eom_token_id")
                     ("tokenizer.ggml.unknown_token_id" . "unk_token_id")
                     ("tokenizer.ggml.seperator_token_id" . "sep_token_id")
                     ("tokenizer.ggml.padding_token_id" . "pad_token_id")
                     ("tokenizer.ggml.mask_token_id" . "mask_token_id")
                     ("tokenizer.ggml.fim_pre_token_id" . "fim_pre_token_id")
                     ("tokenizer.ggml.fim_suf_token_id" . "fim_suf_token_id")
                     ("tokenizer.ggml.fim_mid_token_id" . "fim_mid_token_id")
                     ("tokenizer.ggml.fim_pad_token_id" . "fim_pad_token_id")
                     ("tokenizer.ggml.fim_rep_token_id" . "fim_rep_token_id")
                     ("tokenizer.ggml.fim_sep_token_id" . "fim_sep_token_id")
                     ("tokenizer.ggml.prefix_token_id" . "fim_pre_token_id")
                     ("tokenizer.ggml.suffix_token_id" . "fim_suf_token_id")
                     ("tokenizer.ggml.middle_token_id" . "fim_mid_token_id")))
      (let ((id (funcall getter (car entry))))
        (when (and (integerp id) (<= 0 id) (< id count))
          (puthash (cdr entry) id result))))
    ;; b13726 searches token text only while the corresponding ID is null.
    (dolist (entry
             '(("eot_token_id" . ("<|eot_id|>" "<|im_end|>" "<|end|>"
                                  "<end_of_turn>" "<|endoftext|>" "<|end_of_text|>"
                                  "<EOT>" "_<EOT>" "[EOT]" "<｜end▁of▁sentence｜>"
                                  "<end_of_utterance>"))
               ("eom_token_id" . ("<|eom_id|>"))
               ("fim_pre_token_id" . ("<|fim_prefix|>" "<fim-prefix>" "<fim_prefix>"
                                       "<｜fim▁begin｜>" "<PRE>" "▁<PRE>"
                                       "<|code_prefix|>" "<|prefix|>"
                                       "<|plamo:fim_prefix|>"))
               ("fim_suf_token_id" . ("<|fim_suffix|>" "<fim-suffix>" "<fim_suffix>"
                                       "<｜fim▁hole｜>" "<SUF>" "▁<SUF>"
                                       "<|code_suffix|>" "<|suffix|>"
                                       "<|plamo:fim_suffix|>"))
               ("fim_mid_token_id" . ("<|fim_middle|>" "<fim-middle>" "<fim_middle>"
                                       "<｜fim▁end｜>" "<MID>" "▁<MID>"
                                       "<|code_middle|>" "<|middle|>"
                                       "<|plamo:fim_middle|>"))
               ("fim_pad_token_id" . ("<|fim_pad|>" "<fim-pad>" "<fim_pad>"
                                       "<PAD>" "[PAD]"))
               ("fim_rep_token_id" . ("<|fim_repo|>" "<|repo_name|>" "<fim-repo>"
                                       "<REPO>" "<reponame>"))
               ("fim_sep_token_id" . ("<|file_sep|>" "<|plamo:file_separator|>"))))
      (unless (gethash (car entry) result)
        (let ((spellings (cdr entry)) found)
          (while (and spellings (not found))
            (setq found (gethash (car spellings) ids)
                  spellings (cdr spellings)))
          (when found (puthash (car entry) found result)))))
    result))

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
      (encode-coding-string s 'utf-8-unix t)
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
  (let ((raw (nl-llm-vocab--bytes text)) (escaping nil)
        (hex-remaining 0) (hex-acc 0) out)
    (dotimes (i (length raw))
      (let ((c (aref raw i)))
        (cond
         ((> hex-remaining 0)
          (setq hex-acc
                (logand #xff
                        (+ (ash hex-acc 4)
                           (if (>= c ?a) (+ (- c ?a) 10) (- c ?0))))
                hex-remaining (1- hex-remaining))
          (when (= hex-remaining 0)
            (push hex-acc out)
            (setq hex-acc 0)))
         (escaping
          (cond ((= c ?t) (push ?\t out))
                ((= c ?n) (push ?\n out))
                ((= c ?r) (push ?\r out))
                ((= c ?x) (setq hex-remaining 2))
                (t (push c out)))
          (setq escaping nil))
         ((= c ?\\) (setq escaping t))
         (t (push c out)))))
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
                            (append (cl-subseq map start end) nil)) 'utf-8-unix t)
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
         (pre (or (nl-llm-vocab--get getter "pre")
                  (if (equal model "gemma4") "gemma4" "default")))
         (pieces (nl-llm-vocab--get getter "tokens"))
         (scores (nl-llm-vocab--get getter "scores"))
         (attrs (or (nl-llm-vocab--get getter "token_type")
                    (make-vector (length pieces) 1)))
         (merges0 (nl-llm-vocab--get getter "merges"))
         (ids (make-hash-table :test 'equal :size (max 1 (length pieces))))
         (merges (make-hash-table :test 'equal :size (max 1 (length merges0))))
         (pair-ranks (make-hash-table :test 'equal :size (max 1 (length merges0))))
         (byte-ids (make-vector 256 nil))
         (byte-symbols (make-vector 256 nil))
         (symbol-bytes (make-hash-table :test 'eql :size 256))
         (special (make-hash-table :test 'equal))
         (special-ids (make-hash-table :test 'equal))
         (eog (make-hash-table :test 'eql))
         (attr-bits (make-vector (length pieces) 0))
         (n (length pieces)))
    (unless (and (stringp model) (vectorp pieces))
      (error "GGUF tokenizer metadata lacks model or token array"))
    (dotimes (i n)
      (let* ((s (aref pieces i))
             (a (if (< i (length attrs)) (aref attrs i) 1))
             (bits (nl-llm-vocab--token-type-bits a)))
        (aset attr-bits i bits)
        (when (stringp s)
          (puthash s i ids)
          (when (/= 0 (logand bits 14)) (puthash s i special))
          (when (= a 6)
            (when (and (= (length s) 6) (string-match "\\`<0x\\([[:xdigit:]][[:xdigit:]]\\)>\\'" s))
              (let ((byte (string-to-number (match-string 1 s) 16)))
                (unless (aref byte-ids byte) (aset byte-ids byte i))))))))
    (let ((byte-encode
           (and (member model '("gpt2" "hybriddna"))
                (not (member pre '("gemma4" "granite-embed-multi-311m"
                                   "sarvam-moe" "domyn-small" "mmbert"
                                   "soprano" "whitespace"))))))
    (let ((next 256))
      (dotimes (b 256)
        (let ((cp (if (or (and (<= 33 b) (<= b 126))
                          (and (<= 161 b) (<= b 172))
                          (and (<= 174 b) (<= b 255)))
                      b (prog1 next (setq next (1+ next))))))
          (aset byte-symbols b (char-to-string cp))
          (puthash cp b symbol-bytes))))
    (when byte-encode
      (dotimes (b 256)
        (let ((id (gethash (aref byte-symbols b) ids)))
          (when id (aset byte-ids b id)))))
    (when (vectorp merges0)
      (dotimes (i (length merges0))
        (let ((m (aref merges0 i)))
          (when (stringp m)
            (puthash m i merges)
            (let ((split (and (> (length m) 1) (string-match " " m 1))))
              (when split
                (let ((left (substring m 0 split))
                      (right (substring m (1+ split))))
                  (puthash (cons left right) i pair-ranks))))))))
    (setq special-ids (nl-llm-vocab--special-id-table getter model n ids))
    (let ((control-ids '("eot_token_id" "eom_token_id" "fim_pre_token_id"
                         "fim_suf_token_id" "fim_mid_token_id" "fim_pad_token_id"
                         "fim_rep_token_id" "fim_sep_token_id")))
      (dolist (key control-ids)
        (let ((id (gethash key special-ids)))
          (when id (aset attr-bits id (logior 4 (aref attr-bits id)))))))
    (let ((eog-texts '("<|eot_id|>" "<|eot|>" "<|im_end|>" "<|end|>"
                       "<|return|>" "<|call|>" "<|flush|>" "<|calls|>"
                       "<end_of_turn>" "<|endoftext|>" "</s>" "<|eom_id|>"
                       "<EOT>" "_<EOT>" "[EOT]" "[EOS]" "<|end_of_text|>"
                       "<end_of_utterance>" "<eos>" "<turn|>" "<|tool_response>"
                       "<｜end▁of▁sentence｜>" "[e~[" "<|ifm|im_end|>")))
      (dotimes (id n)
        (when (or (member (aref pieces id) eog-texts)
                  (and (equal pre "flint")
                       (member (aref pieces id) '("<|user|>" "<|observation|>"))))
          (aset attr-bits id (logior 4 (aref attr-bits id))))))
    (dotimes (id n)
      (let ((text (aref pieces id)) (bits (aref attr-bits id)))
        (when (and (/= 0 (logand bits 4)) (string-match-p "unused" text))
          (aset attr-bits id (logior bits 16)))))
    ;; b13726 classifies these four prompt markers as user-defined regardless
    ;; of the token_type array.
    (dotimes (id n)
      (when (member (aref pieces id)
                    '("<|channel|>" "<|message|>" "<|start|>" "<|constrain|>"))
        (aset attrs id 4)
        (aset attr-bits id 8)))
    (setq special (make-hash-table :test 'equal)
          eog (make-hash-table :test 'eql))
    (dotimes (id n)
      (let ((bits (aref attr-bits id)) (text (aref pieces id)))
        (when (/= 0 (logand bits 14)) (puthash text id special))))
    (nl-llm-vocab--add-reference-eog pieces special-ids eog pre)
    (dolist (key '("eos_token_id" "eot_token_id" "eom_token_id"))
      (let ((id (gethash key special-ids))) (when id (puthash id t eog))))
    (when (equal pre "soprano")
      (let ((id (gethash "eos_token_id" special-ids))) (when id (puthash id t eog))))
    ;; Harmony and Gemma/Plamo/Beam exceptions from load().
    (let ((return-id (gethash "<|return|>" ids))
          (call-p (or (gethash "<|call|>" ids) (gethash "<|calls|>" ids)))
          (flush-id (gethash "<|flush|>" ids))
          (end-id (gethash "<|end|>" ids))
          (tool-response (gethash "<|tool_response>" ids))
          (plamo-eos (gethash "<|plamo:eos|>" ids))
          (beam-marker (gethash "<rfl:parameter name=\"" ids)))
      (when (and end-id call-p (or return-id flush-id))
        (remhash end-id eog)
        (aset attr-bits end-id 8)
        (aset attrs end-id 4))
      (when (or tool-response plamo-eos beam-marker)
        (dotimes (id n)
          (when (and (equal (aref pieces id) "</s>") (gethash id eog))
            (remhash id eog)
            (aset attr-bits id 1)
            (aset attrs id 1)))))
    (setq special (make-hash-table :test 'equal))
    (dotimes (id n)
      (when (/= 0 (logand (aref attr-bits id) 14))
        (puthash (aref pieces id) id special)))
    (let ((special-rstrip (nl-llm-vocab--build-special-rstrip model-name special))
          (special-lstrip (make-hash-table :test 'eql))
          (general-arch (or (funcall getter "general.architecture") ""))
          (model-lower (downcase (or model-name ""))))
      (cond
       ((or (cl-some (lambda (name) (string-match-p (regexp-quote name) pre))
                     '("jina-v2-de" "jina-v2-es" "jina-v2-code" "mmbert"))
            (cl-some (lambda (name) (string-match-p (regexp-quote name) general-arch))
                     '("nomic-bert-moe" "jina-bert-v3")))
        (let ((id (gethash "<mask>" ids))) (when id (puthash id t special-lstrip))))
       ((or (string-match-p "phi-3" model-lower) (string-match-p "phi3" model-lower))
        (maphash (lambda (_text id) (puthash id t special-rstrip)) special)
        (let ((id (gethash "</s>" ids))) (when id (puthash id t special-rstrip)))
        (dolist (text '("<unk>" "<s>" "<|endoftext|>"))
          (let ((id (gethash text ids))) (when id (remhash id special-rstrip)))))
       ((equal general-arch "aion")
        (dolist (text '("<|assistant|>" "<|end|>" "<|user|>" "<|system|>"
                        "<|tool|>" "<|/tool|>" "<|tool_call|>" "<|/tool_call|>"
                        "<|tool_response|>" "<|tag|>"))
          (let ((id (gethash text ids))) (when id (puthash id t special-rstrip)))))
       ((string-match-p "modern-bert" model-lower)
        (let ((id (gethash "[MASK]" ids))) (when id (puthash id t special-lstrip)))))
      (nl-llm-vocab--make
       :model model :pre pre :pieces pieces :scores scores :attrs attrs
       :attr-bits attr-bits :special-lstrip special-lstrip
       :special-order
       (cl-stable-sort
        (let (ordered)
          (dotimes (id n)
            (when (/= 0 (logand (aref attr-bits id) 14))
              (push id ordered)))
          ordered)
        (lambda (a b)
          (> (length (aref pieces a)) (length (aref pieces b)))))
       :ids ids :merges merges :byte-ids byte-ids :eog eog :special special
       :pair-ranks pair-ranks
       :special-trie (nl-llm-vocab--build-special-trie special)
       :special-rstrip special-rstrip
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
       :ugm-add-space (nl-llm-vocab--bool-default getter "add_space_prefix"
                                                   (equal model "llama"))
       :ugm-merge-spaces (nl-llm-vocab--bool getter "remove_extra_whitespaces")
       :ugm-escape-spaces (nl-llm-vocab--bool-default getter "escape_whitespaces" t)
       :ugm-space-suffix (nl-llm-vocab--bool getter "treat_whitespace_as_suffix")
       :escape-whitespaces
       (member pre '("gemma4" "granite-embed-multi-311m" "sarvam-moe"
                     "domyn-small" "mmbert"))
       :add-bos (let ((value (nl-llm-vocab--bool-default
                             getter "add_bos_token"
                             (or (member model '("llama" "bert"))
                                 (member pre '("llama3" "llama-v3" "llama-bpe"
                                               "falcon3" "falcon-h1" "midm-2.0"
                                               "jina-v5-nano" "lfm2" "tekken" "pixtral"
                                               "tekken-num3" "chameleon"
                                               "nemotron-3.5-embed"
                                               "granite-embed-multi-311m"))))))
                    ;; llama_vocab::impl::load forces BOS after metadata only
                    ;; for the Gemma 4 pre-tokenizer.
                    (if (member pre '("gemma4" "granite-embed-multi-311m")) t value))
       :add-space-prefix (nl-llm-vocab--bool-default getter "add_space_prefix"
                                                     (member model '("llama" "llama-spm")))
       :remove-extra-whitespaces (nl-llm-vocab--bool getter "remove_extra_whitespaces")
       :clean-spaces (nl-llm-vocab--bool-default
                      getter "clean_spaces"
                      (and (member model '("gpt2" "hybriddna" "whitespace" "bert"))
                           (not (member
                                 pre
                                 '("flint" "minicpm5" "lfm2" "deepseek-llm"
                                   "deepseek-coder" "deepseek-v3" "spark2_5"
                                   "youtu" "gemma4" "granite-embed-multi-311m"
                                   "sarvam-moe" "command-r" "qwen2"
                                   "deepseek-r1-qwen" "kormo" "f2llmv2"
                                   "domyn-edge" "raon" "bilge" "qwen35"
                                   "qwen4" "dbrx" "poro-chat" "chatglm-bpe"
                                   "glm4" "glm5" "viking" "tekken" "pixtral"
                                   "tekken-num3" "smollm" "exaone4" "exaone-moe"
                                   "chameleon" "gpt-4o" "llama4" "kanana2"
                                   "talkie" "inkling2" "granite-embed-multi-97m"
                                   "tiny_aya" "cohere2moe" "superbpe" "trillion"
                                   "granite-docling" "bailingmoe" "bailingmoe2"
                                   "llada-moe" "seed-coder" "hunyuan"
                                   "hunyuan-dense" "hy_v4" "joyai-llm" "kimi-k2"
                                   "ufakzeka" "grok-2" "afmoe" "laguna"
                                   "minimax-m2" "solar-open" "mellum2"
                                   "k2-horizon" "zonos3")))))
       :ignore-merges (or (member pre '("minicpm5" "youtu" "qwen4"
                                        "nemotron-3.5-embed"))
                          (member pre '("llama3" "llama-v3" "llama-bpe"
                                        "falcon3" "falcon-h1" "midm-2.0"
                                        "jina-v5-nano" "lfm2")))
       :metaspace-prepend-scheme
       (let ((scheme (funcall getter "tokenizer.ggml.metaspace.prepend_scheme")))
         (or scheme (if (equal pre "mmbert") "always" "never")))
       :add-eos (nl-llm-vocab--bool-default getter "add_eos_token"
                                               (equal model "t5"))
       :add-sep (nl-llm-vocab--bool-default
                 getter "add_sep_token"
                 (or (equal model "bert")
                     (member pre '("jina-v1-en" "jina-v2-code" "roberta-bpe"))))
       :nfc (nl-llm-vocab--bool getter "normalizer.nfc")
       :lowercase (nl-llm-vocab--bool-default getter "normalizer.lowercase" t)
       :strip-accents (nl-llm-vocab--bool-default
                       getter "normalizer.strip_accents"
                       (nl-llm-vocab--bool-default getter "normalizer.lowercase" t)))))))

(defun nl-llm-vocab-piece (v id)
  "Return ID's b13726 token-to-piece bytes from V."
  (unless (and (integerp id) (<= 0 id) (< id (length (nl-llm-vocab-pieces v))))
    (error "Token id out of range: %S" id))
  (nl-llm-vocab--token-to-piece-bytes v id t 0))

(defun nl-llm-vocab--decode-utf8-replacement (bytes)
  "Decode BYTES like b13726 unicode_cpts_from_utf8.
Invalid bytes each become U+FFFD; scanning resumes at the next byte."
  (let ((i 0) (n (length bytes)) parts)
    (while (< i n)
      (let* ((first (aref bytes i))
             (width (cond ((< first #x80) 1)
                          ((= 0 (logand first #x40)) 0)
                          ((= 0 (logand first #x20)) 2)
                          ((= 0 (logand first #x10)) 3)
                          ((= 0 (logand first #x08)) 4)
                          (t 0)))
             (valid (and (> width 0) (<= (+ i width) n)))
             (codepoint first))
        (when (and valid (> width 1))
          (let ((j 1))
            (while (and valid (< j width))
              (setq valid (= #x80 (logand (aref bytes (+ i j)) #xc0)))
              (setq j (1+ j))))
          (when valid
            (setq codepoint
                  (logior (ash (logand first (aref [0 #x1f #x1f #xf #x7] width))
                               (* 6 (1- width)))
                          (let ((value 0) (j 1))
                            (while (< j width)
                              (setq value (logior (ash value 6)
                                                  (logand (aref bytes (+ i j)) #x3f)))
                              (setq j (1+ j)))
                            value)))
            (setq valid
                  (or (= width 1)
                      (and (= width 2) (>= codepoint #x80))
                      (and (= width 3) (>= codepoint #x800))
                      (and (= width 4) (<= #x10000 codepoint #x10ffff))))))
        (if valid
            (push (char-to-string codepoint) parts)
          (setq width 1)
          (push (char-to-string #xfffd) parts))
        (setq i (+ i width))))
    (apply #'concat (nreverse parts))))

(defun nl-llm-vocab--decode-utf8-ugm (bytes)
  "Decode BYTES for UGM while preserving malformed-byte boundaries.
Malformed bytes are encoded as an escaped private marker for the UGM
normalizer, which must bypass charsmap lookup for those bytes."
  (let ((i 0) (n (length bytes)) parts)
    (while (< i n)
      (let* ((first (aref bytes i))
             (width (cond ((< first #x80) 1)
                          ((= 0 (logand first #x40)) 0)
                          ((= 0 (logand first #x20)) 2)
                          ((= 0 (logand first #x10)) 3)
                          ((= 0 (logand first #x08)) 4)
                          (t 0)))
             (valid (and (> width 0) (<= (+ i width) n)))
             (codepoint first))
        (when (and valid (> width 1))
          (let ((j 1))
            (while (and valid (< j width))
              (setq valid (= #x80 (logand (aref bytes (+ i j)) #xc0)))
              (setq j (1+ j))))
          (when valid
            (setq codepoint
                  (logior (ash (logand first (aref [0 #x1f #x1f #xf #x7] width))
                               (* 6 (1- width)))
                          (let ((value 0) (j 1))
                            (while (< j width)
                              (setq value (logior (ash value 6)
                                                  (logand (aref bytes (+ i j)) #x3f)))
                              (setq j (1+ j)))
                            value)))
            (setq valid
                  (or (= width 1)
                      (and (= width 2) (>= codepoint #x80))
                      (and (= width 3) (>= codepoint #x800))
                      (and (= width 4) (<= #x10000 codepoint #x10ffff))))))
        (if valid
            (if (= codepoint nl-llm-vocab--ugm-invalid-marker)
                (push (string codepoint codepoint) parts)
              (push (char-to-string codepoint) parts))
          (push (string nl-llm-vocab--ugm-invalid-marker
                        (+ nl-llm-vocab--ugm-invalid-marker first)) parts))
        (setq i (+ i (if valid width 1)))))
    (apply #'concat (nreverse parts))))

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
      (let* ((parent (/ (1- i) 2)) (parent-item (aref heap parent))
             (rank (aref item 0)) (parent-rank (aref parent-item 0))
             (position (aref item 1)) (parent-position (aref parent-item 1)))
        (if (not (or (< rank parent-rank)
                     (and (= rank parent-rank) (< position parent-position))))
            (setq done t)
          (aset heap i parent-item)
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
                 (left-item (aref heap left))
                 (right-item (and (< right count) (aref heap right)))
                 (left-rank (aref left-item 0))
                 (right-rank (and right-item (aref right-item 0)))
                 (child (if (and right-item
                                 (or (< right-rank left-rank)
                                     (and (= right-rank left-rank)
                                          (< (aref right-item 1)
                                             (aref left-item 1))))) right left))
                 (child-item (aref heap child))
                 (last-rank (aref last 0)) (child-rank (aref child-item 0)))
            (if (or (< last-rank child-rank)
                    (and (= last-rank child-rank)
                         (< (aref last 1) (aref child-item 1))))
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

(defun nl-llm-vocab--partition (v text parse-special)
  "Partition TEXT into b13726 raw fragments and special token IDs.
Each result is a cons whose car is `raw' or `token'."
  (let ((case-fold-search nil)
        (fragments (if (string-empty-p text) nil (list (cons 'raw text))) )
        (specials nil))
    (setq specials (nl-llm-vocab-special-order v))
    (dolist (id specials)
      (let* ((bits (aref (nl-llm-vocab-attr-bits v) id))
             (is-ignored (and (not parse-special)
                              (/= 0 (logand bits 6))))
             (needle (aref (nl-llm-vocab-pieces v) id)))
        (unless is-ignored
          (let (next)
            (dolist (fragment fragments)
              (if (not (eq (car fragment) 'raw))
                  (push fragment next)
                (let ((source (cdr fragment)) (start 0) (n (length (cdr fragment))))
                  (while (and (< start n)
                              (string-match (regexp-quote needle) source start))
                    (let* ((match (match-beginning 0))
                           (end (match-end 0))
                           (left (substring source start match))
                           (right (substring source end)))
                      (when (or (/= 0 (logand bits 32))
                                (gethash id (nl-llm-vocab-special-lstrip v)))
                        (setq left (replace-regexp-in-string
                                    "[ \t\n\r\v\f]+\\'" "" left)))
                      (when (not (string-empty-p left))
                        (push (cons 'raw left) next))
                      (push (cons 'token id) next)
                      (when (or (/= 0 (logand bits 64))
                                (gethash id (nl-llm-vocab-special-rstrip v)))
                        (setq right (replace-regexp-in-string
                                     "\\`[ \t\n\r\v\f]+" "" right)))
                      (setq source right start 0 n (length right))))
                  (when (not (string-empty-p source))
                    (push (cons 'raw source) next)))))
            (setq fragments (nreverse next))))))
    fragments))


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

(defun nl-llm-vocab--gpt2-chunks (text &optional no-contractions bailing seed minicpm exaone)
  "Split TEXT with GPT-2 rules; extra flags select source tokenizer variants."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let* ((start i) (c (aref text i))
             (contraction
              (and (not no-contractions) (= c ?') (< (1+ i) n)
                   (let ((rest (substring text (1+ i))) found)
                     (dolist (suffix '("re" "ve" "ll" "s" "t" "m" "d"))
                       (when (and (null found)
                                  (<= (length suffix) (length rest))
                                  (equal suffix
                                         (let ((prefix (substring rest 0 (length suffix))))
                                           (if (or bailing seed minicpm exaone)
                                               (downcase prefix) prefix))))
                         (setq found suffix)))
                     found))))
        (if contraction
            (progn
              (setq i (+ i 1 (length contraction)))
              (push (substring text start i) out))
          (let* ((space-prefix (and (= c ?\s) (< (1+ i) n)
                                    (not (and minicpm
                                              (nl-llm-unicode-digit-p
                                               (aref text (1+ i)))))))
                 (exaone-prefix (and exaone (/= c ?\r) (/= c ?\n)
                                     (not (nl-llm-unicode-letter-p c))
                                     (not (nl-llm-unicode-digit-p c))
                                     (< (1+ i) n)
                                     (nl-llm-unicode-letter-p (aref text (1+ i)))))
             (minicpm-prefix (and minicpm (/= c ?\r) (/= c ?\n)
                                  (not (nl-llm-unicode-letter-p c))
                                  (not (nl-llm-unicode-digit-p c))
                                  (< (1+ i) n)
                                  (nl-llm-unicode-letter-p (aref text (1+ i)))))
                 (bailing-prefix (and bailing (/= c ?\r) (/= c ?\n)
                                      (not (nl-llm-unicode-letter-p c))
                                      (not (nl-llm-unicode-digit-p c))
                                      (< (1+ i) n)
                                      (nl-llm-unicode-letter-p (aref text (1+ i)))))
                 (base (if (or space-prefix exaone-prefix bailing-prefix
                               minicpm-prefix)
                           (aref text (1+ i)) c))
                 (kind (cond ((nl-llm-unicode-letter-p base) 1)
                             ((nl-llm-unicode-digit-p base) 2)
                             ((nl-llm-unicode-space-p base) 3)
                             (t 4))))
            (when (and (or space-prefix exaone-prefix bailing-prefix
                           minicpm-prefix)
                       (/= kind 2) (/= kind 3))
              (setq i (1+ i)))
            (if (= kind 3)
                (let ((j i) (newline-end nil))
                  (while (and (< j n) (nl-llm-unicode-space-p (aref text j)))
                    (setq j (1+ j)))
                  (when (or bailing seed minicpm exaone)
                    (let ((k j))
                      (while (and (> k i)
                                  (not (memq (aref text (1- k)) '(?\r ?\n))))
                        (setq k (1- k)))
                      (when (> k i) (setq newline-end k))))
                  (setq i (or newline-end
                              (if (and (< j n) (> (- j i) 1)
                                       (not (and minicpm
                                                 (nl-llm-unicode-digit-p
                                                  (aref text j)))))
                                  (1- j) j)))
                  (push (substring text start i) out))
              (setq i (1+ i))
              (while (and (not (and (or bailing seed) (not minicpm) (= kind 2))) (< i n)
                          (pcase kind
                            (1 (or (nl-llm-unicode-letter-p (aref text i))
                                   (and exaone (nl-llm-unicode-mark-p (aref text i)))
                                   (and exaone (= (aref text i) ?\s)
                                        (< (1+ i) n)
                                        (nl-llm-unicode-letter-p
                                         (aref text (1+ i))))))
                            (2 (nl-llm-unicode-digit-p (aref text i)))
                            (4 (not (or (nl-llm-unicode-space-p (aref text i))
                                        (nl-llm-unicode-letter-p (aref text i))
                                        (nl-llm-unicode-digit-p (aref text i)))))))
                (setq i (1+ i)))
              (when (and (or bailing minicpm) (= kind 4))
                (while (and (< i n) (or (= (aref text i) ?\r)
                                        (= (aref text i) ?\n)))
                  (setq i (1+ i))))
              (when (and exaone (= kind 4) (< i n)
                         (memq (aref text i) '(?\r ?\n ?/)))
                (setq i (1+ i)))
              (if (and minicpm (= kind 2))
                  (let ((end i))
                    (setq i start)
                    (while (< i end)
                      (let ((next (min end (+ i 3))))
                        (push (substring text i next) out)
                        (setq i next)))
                    (setq i end))
                (push (substring text start i) out)))))))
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
              (setq out (nconc out (nl-llm-vocab--default-bpe-before-number
                                    (substring text start i)))))
            (let ((end i) (ascii-run (<= ?0 (aref text i) ?9)))
              (while (and (< i n) (nl-llm-unicode-digit-p (aref text i))
                          (eq ascii-run (<= ?0 (aref text i) ?9)))
                (setq i (1+ i)))
              (if ascii-run
                  (while (< end i)
                    (let ((limit (min i (+ end 3))))
                      (setq out (nconc out (list (substring text end limit))))
                      (setq end limit)))
                (setq out (nconc out (list (substring text end i)))))
            (setq start i)))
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

(defun nl-llm-vocab--default-bpe-before-number (text)
  "Split default BPE TEXT before a following number run."
  (let ((end (length text)) (start (length text)) out)
    (while (and (> start 0) (nl-llm-unicode-space-p (aref text (1- start))))
      (setq start (1- start)))
    (when (> start 0)
      (setq out (nl-llm-vocab--gpt2-chunks (substring text 0 start) t)))
    (when (< start end)
      (let ((split (if (> (- end start) 1) (1- end) start)))
        (when (> split start)
          (setq out (nconc out (list (substring text start split)))))
        (setq out (nconc out (list (substring text split end))))))
    out))

(defun nl-llm-vocab--qwen-chunks (text &optional marks no-contractions max-digits joiners)
  "Split Qwen input with the b13726 Unicode callback rules."
  (let ((i 0) (n (length text)) (start 0) out)
    (cl-labels ((letter (c) (or (nl-llm-unicode-letter-p c)
                                 (and marks (nl-llm-unicode-mark-p c))
                                 (and joiners (memq c '(#x200c #x200d)))))
                (number (c) (nl-llm-unicode-digit-p c))
                (space (c) (nl-llm-unicode-space-p c))
                (emit (end) (when (> end start)
                              (push (substring text start end) out)
                              (setq start end))))
      (while (< i n)
        (let* ((c (aref text i)) (next (and (< (1+ i) n) (aref text (1+ i)))))
          (cond
           ((and (not no-contractions) (= c ?') next
                 (member (downcase (char-to-string next)) '("s" "t" "m" "d")))
            (setq i (+ i 2)) (emit i))
           ((and (not no-contractions) (= c ?') (< (+ i 2) n)
                 (member (downcase (substring text (1+ i) (+ i 3))) '("re" "ve" "ll")))
            (setq i (+ i 3)) (emit i))
           ((and (/= c ?\n) (/= c ?\r) (not (number c))
                 (or (letter c) (and next (letter next))))
            (unless (letter c) (setq i (1+ i)))
            (while (and (< i n) (letter (aref text i))) (setq i (1+ i)))
            (emit i))
           ((number c)
            (setq i (1+ i))
            (if max-digits
                (let ((count 1))
                  (while (and (< i n) (< count max-digits) (number (aref text i)))
                    (setq i (1+ i) count (1+ count))))
              nil)
            (emit i))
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

(defun nl-llm-vocab--llama3-chunks (text &optional jais2)
  "Split TEXT with b13726's llama3 callbacks; JAIS2 cascades whitespace."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let* ((start i) (c (aref text i))
             (next (and (< (1+ i) n) (aref text (1+ i)))))
        (cond
         ((and (= c ?') next
               (member (downcase (char-to-string next)) '("s" "t" "m" "d")))
          (setq i (+ i 2))
          (push (substring text start i) out))
         ((and (= c ?') next (< (+ i 2) n)
               (member (concat (downcase (char-to-string next))
                               (downcase (char-to-string (aref text (+ i 2)))))
                       '("re" "ve" "ll")))
          (setq i (+ i 3))
          (push (substring text start i) out))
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
          (let ((j i) last-newline cascaded)
            (while (and (< j n) (nl-llm-unicode-space-p (aref text j)))
              (when (or (= (aref text j) ?\n) (= (aref text j) ?\r))
                (setq last-newline (1+ j)))
              (setq j (1+ j)))
            (cond (last-newline (setq i last-newline))
                  ((and jais2 (> j i))
                   (setq cascaded t)
                   (let ((limit
                          (if (< j n) (1- j) j)))
                   (when (= limit i) (setq limit j))
                   (while (< i limit)
                     (let ((remaining (- limit i))
                           (size 512))
                       (while (and (> size remaining) (> size 1))
                         (setq size (/ size 2)))
                       (push (substring text i (+ i size)) out)
                       (setq i (+ i size))))))
                  ((> j i) (setq i (if (and (> (- j i) 1) (< j n)) (1- j) j)))
                  (t (setq i (1+ i))))
            (unless cascaded
              (push (substring text start i) out)))))))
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
                     (while (>= (- j run) 3)
                       (when (< start run)
                         (push (substring chunk start run) pieces))
                       (push (substring chunk run (+ run 3)) pieces)
                       (setq run (+ run 3) start run))
                     (setq j (max j run)))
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

(defun nl-llm-vocab--deepseek3-chunks (text &optional spark)
  "Split TEXT with the b13726 DeepSeek V3 callback patterns."
  (let ((i 0) (pending 0) (n (length text)) out)
    (while (< i n)
      (let* ((c (aref text i)) (j i) matched)
        ;; The callback sequence begins with num3 and cjk_run.
        (when (nl-llm-unicode-digit-p c)
          (setq j (1+ i))
          (while (and (< j n) (< (- j i) 3)
                      (nl-llm-unicode-digit-p (aref text j)))
            (setq j (1+ j)))
          (setq matched t))
        (unless matched
          (when (or (and (<= #x4e00 c) (<= c #x9fa5))
                    (and (<= #x3040 c) (<= c #x309f))
                    (and (<= #x30a0 c) (<= c #x30ff)))
            (setq j (1+ i))
            (while (and (< j n)
                        (let ((d (aref text j)))
                          (or (and (<= #x4e00 d) (<= d #x9fa5))
                              (and (<= #x3040 d) (<= d #x309f))
                              (and (<= #x30a0 d) (<= d #x30ff)))))
              (setq j (1+ j)))
            (setq matched t)))
        (unless matched
        (when (and (or (and (<= #x21 c) (<= c #x2f))
                       (and (<= #x3a c) (<= c #x40))
                       (and (<= #x5b c) (<= c #x60))
                       (and (<= #x7b c) (<= c #x7e))
                       )
                   (< (1+ i) n)
                   (let ((next (aref text (1+ i))))
                     (or (and (<= ?A next) (<= next ?Z))
                         (and (<= ?a next) (<= next ?z)))))
          (setq j (1+ i))
          (while (and (< j n)
                      (let ((next (aref text j)))
                        (or (and (<= ?A next) (<= next ?Z))
                            (and (<= ?a next) (<= next ?z)))))
            (setq j (1+ j)))
          (setq matched t))
        )
        (unless matched
          (let* ((letter-mark (or (nl-llm-unicode-letter-p c)
                                  (nl-llm-unicode-mark-p c)))
                 (prefix (and (not (memq c '(?\r ?\n)))
                              (not (nl-llm-unicode-letter-p c))
                              (not (nl-llm-unicode-punct-p c))
                              (not (nl-llm-unicode-symbol-p c))))
                 (first (and prefix (< (1+ i) n)
                             (let ((next (aref text (1+ i))))
                               (and (or (nl-llm-unicode-letter-p next)
                                        (nl-llm-unicode-mark-p next))
                                    ;; cjk_run is a prior regex pass. Its
                                    ;; matched chunk must not take this prefix.
                                    (not (or (and (<= #x4e00 next)
                                                  (<= next #x9fa5))
                                             (and (<= #x3040 next)
                                                  (<= next #x309f))
                                             (and (<= #x30a0 next)
                                                  (<= next #x30ff)))))))))
            (when (or letter-mark first)
              (setq j (if first (1+ i) i))
              (while (and (< j n)
                          (or (nl-llm-unicode-letter-p (aref text j))
                              (nl-llm-unicode-mark-p (aref text j))))
                (setq j (1+ j)))
              (setq matched t))))
        (unless matched
          (let* ((next (and (< (1+ i) n) (aref text (1+ i))))
                 (next-cjk (and next
                                (or (and (<= #x4e00 next) (<= next #x9fa5))
                                    (and (<= #x3040 next) (<= next #x309f))
                                    (and (<= #x30a0 next) (<= next #x30ff)))))
                 (space-prefix
                  (and (= c ?\s) next (not next-cjk)
                       (or (nl-llm-unicode-punct-p next)
                           (nl-llm-unicode-symbol-p next))))
                 (punct (or (nl-llm-unicode-punct-p c)
                            (nl-llm-unicode-symbol-p c))))
            (when (or punct space-prefix)
              (setq j (if space-prefix (1+ i) i))
              (while (and (< j n)
                          (or (nl-llm-unicode-punct-p (aref text j))
                              (nl-llm-unicode-symbol-p (aref text j))))
                (setq j (1+ j)))
              (unless spark
                (while (and (< j n) (memq (aref text j) '(?\r ?\n)))
                  (setq j (1+ j))))
              (setq matched t))))
        (unless matched
          (when (and spark (memq c '(?\r ?\n)))
            ;; Spark's source regex has the one-character CR/LF alternative
            ;; before generic whitespace.  Consecutive identical line
            ;; endings stay in one regex run; a space before them is emitted
            ;; by the preceding whitespace alternative.
            (setq j (1+ i) matched t)))
        (unless matched
          (when (nl-llm-unicode-space-p c)
            (let ((end (1+ i)) line-end)
              (while (and (< end n) (nl-llm-unicode-space-p (aref text end)))
                (setq end (1+ end)))
              (let ((k i))
                (while (< k end)
                  (when (memq (aref text k) '(?\r ?\n))
                    (setq line-end (1+ k)))
                  (setq k (1+ k))))
              (setq j (if spark end (or line-end end)))
              ;; CJK runs were isolated by the preceding regex pass, so a
              ;; whitespace run before CJK is at the end of this chunk.
              (let ((digit-next
                     (and (< j n)
                          (nl-llm-unicode-digit-p (aref text j))))
                    (cjk-next
                     (and (< j n)
                          (let ((next (aref text j)))
                            (or (and (<= #x4e00 next) (<= next #x9fa5))
                                (and (<= #x3040 next) (<= next #x309f))
                                (and (<= #x30a0 next) (<= next #x30ff)))))))
                (cond
                 ((or (and line-end (not spark))
                      digit-next cjk-next (= j n))
                  (setq matched t))
                 ((> (- j i) 1) (setq j (1- j) matched t))
                 (t (setq matched t)))))))
        (if matched
            (progn
              (when (< pending i) (push (substring text pending i) out))
              (push (substring text i j) out)
              (setq i j pending j))
          (setq i (1+ i)))))
    (when (< pending n) (push (substring text pending n) out))
    (nreverse out)))

(defun nl-llm-vocab--afmoe-script-p (c)
  "Return non-nil when C belongs to an AFMOE grouped script range."
  (or (and (<= #x4e00 c) (<= c #x9fff))
      (and (<= #x3400 c) (<= c #x4dbf))
      (and (<= #xf900 c) (<= c #xfaff))
      (and (<= #x3040 c) (<= c #x30ff))
      (and (<= #xff65 c) (<= c #xff9f))
      (and (<= #x2f00 c) (<= c #x2f5f))
      (and (<= #x0e00 c) (<= c #x0e7f))
      (and (<= #x0e80 c) (<= c #x0eff))
      (and (<= #x1780 c) (<= c #x17ff))
      (and (<= #x1000 c) (<= c #x109f))
      (and (<= #xa9e0 c) (<= c #xa9ff))
      (and (<= #xaa60 c) (<= c #xaa7f))
      (and (<= #x1100 c) (<= c #x11ff))
      (and (<= #xac00 c) (<= c #xd7af))))

(defun nl-llm-vocab--afmoe-chunks (text)
  "Split decimal and AFMOE script runs before DeepSeek3 spans in TEXT."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (let ((c (aref text i)))
        (cond
         ((nl-llm-unicode-decimal-p c)
          (when (< start i)
            (setq out (nconc (reverse
                              (nl-llm-vocab--deepseek3-chunks
                               (substring text start i))) out)))
          (let ((end i))
            (while (and (< i n)
                        (nl-llm-unicode-decimal-p (aref text i)))
              (setq i (1+ i)))
            (let ((remainder (% (- i end) 3)) (first t))
              (when (= remainder 0) (setq remainder 3))
              (while (< end i)
                (let ((next (min i (+ end (if first remainder 3)))))
                  (push (substring text end next) out)
                  (setq
                        end next first nil))))
            (setq start i)))
         ((nl-llm-vocab--afmoe-script-p c)
          (when (< start i)
            (setq out (nconc (reverse
                              (nl-llm-vocab--deepseek3-chunks
                               (substring text start i))) out)))
          (let ((end i))
            (while (and (< i n)
                        (nl-llm-vocab--afmoe-script-p (aref text i)))
              (setq i (1+ i)))
            (push (substring text end i) out)
            (setq start i)))
         (t (setq i (1+ i))))))
    (when (< start n)
      (setq out (nconc (reverse
                        (nl-llm-vocab--deepseek3-chunks
                         (substring text start n))) out)))
    (nreverse out)))

(defun nl-llm-vocab--soprano-normalize (text)
  "Lowercase TEXT and collapse each whitespace run to one ASCII space."
  (let ((i 0) (n (length text)) (space nil) out)
    (while (< i n)
      (let ((c (aref text i)))
        (if (nl-llm-unicode-space-p c)
            (unless space (push " " out) (setq space t))
          (setq space nil)
          (push (if (= c #x0130) "i\u0307"
                  (downcase (char-to-string c))) out)))
      (setq i (1+ i)))
    (mapconcat #'identity (nreverse out) "")))

(defun nl-llm-vocab--soprano-chunks (text)
  "Split normalized TEXT with the Soprano number, space, word, and symbol rules."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let* ((start i) (c (aref text i))
             (kind (cond ((nl-llm-unicode-digit-p c) 1)
                         ((nl-llm-unicode-space-p c) 2)
                         ((or (nl-llm-unicode-letter-p c) (= c ?_)) 3)
                         (t 4))))
        (setq i (1+ i))
        (while (and (< i n)
                    (pcase kind
                      (1 nil)
                      (2 (nl-llm-unicode-space-p (aref text i)))
                      (3 (or (nl-llm-unicode-letter-p (aref text i))
                             (= (aref text i) ?_)))
                      (4 (and (not (nl-llm-unicode-space-p (aref text i)))
                              (not (nl-llm-unicode-letter-p (aref text i)))
                              (not (nl-llm-unicode-digit-p (aref text i)))
                              (/= (aref text i) ?_)))))
          (setq i (1+ i)))
        (push (substring text start i) out)))
    (nreverse out)))

(defun nl-llm-vocab--whitespace-chunks (text)
  "Split TEXT into the non-whitespace runs selected by the reference regex."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (if (nl-llm-unicode-space-p (aref text i))
          (setq i (1+ i))
        (let ((start i))
          (setq i (1+ i))
          (while (and (< i n)
                      (not (nl-llm-unicode-space-p (aref text i))))
            (setq i (1+ i)))
          (push (substring text start i) out))))
    (nreverse out)))

(defun nl-llm-vocab--laguna-chunks (text)
  "Apply Laguna's line-prefix split, then Qwen2 rules to each segment."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (if (or (= (aref text i) ?\n)
              (and (= (aref text i) ?\r) (< (1+ i) n)
                   (= (aref text (1+ i)) ?\n)))
          (progn
            (when (< start i)
              (setq out (nconc (reverse (nl-llm-vocab--qwen-chunks
                                         (substring text start i))) out)))
            (let ((line-start i))
              (while (or (and (< i n) (= (aref text i) ?\n))
                         (and (< (1+ i) n) (= (aref text i) ?\r)
                              (= (aref text (1+ i)) ?\n)))
                (setq i (+ i (if (= (aref text i) ?\r) 2 1))))
              (while (and (< i n) (/= (aref text i) ?\n)
                          (not (and (= (aref text i) ?\r) (< (1+ i) n)
                                    (= (aref text (1+ i)) ?\n))))
                (setq i (1+ i)))
              (setq out (nconc (reverse (nl-llm-vocab--qwen-chunks
                                         (substring text line-start i))) out))
              (setq start i)))
        (setq i (1+ i))))
    (when (< start n)
      (setq out (nconc (reverse (nl-llm-vocab--qwen-chunks
                                 (substring text start n))) out)))
    (nreverse out)))

(defun nl-llm-vocab--zonos3-punct-p (c)
  "Return non-nil when C belongs to Zonos3's punctuation candidate set."
  (and (not (nl-llm-unicode-space-p c))
       (not (nl-llm-unicode-letter-p c))
       (not (nl-llm-unicode-digit-p c))))

(defun nl-llm-vocab--zonos3-chunks (text)
  "Split TEXT with Zonos3's whole-text regex and left-grouped number runs."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (let* ((c (aref text i))
             (prefix (and (= c ?\s) (< (1+ i) n)
                          (nl-llm-vocab--zonos3-punct-p (aref text (1+ i)))))
             (punct-start (if prefix (1+ i) i))
             (punct-end punct-start))
        (cond
         ((nl-llm-unicode-digit-p c)
          (when (< start i)
            (setq out (nconc out (list (substring text start i)))))
          (let ((end i))
            (while (and (< i n) (nl-llm-unicode-digit-p (aref text i)))
              (setq i (1+ i)))
            (while (< end i)
              (let ((next (min i (+ end 3))))
                (setq out (nconc out (list (substring text end next))))
                (setq end next)))
            (setq start i)))
         ((progn
            (while (and (< punct-end n)
                        (nl-llm-vocab--zonos3-punct-p (aref text punct-end)))
              (setq punct-end (1+ punct-end)))
            (>= (- punct-end punct-start) 2))
          (when (< start i)
            (setq out (nconc out (list (substring text start i)))
                  start i))
          (setq i punct-end)
          (while (and (< i n) (memq (aref text i) '(?\r ?\n ?/)))
            (setq i (1+ i)))
          (setq out (nconc out (list (substring text start i))) start i))
         ((= c ?\s)
          (let ((end i))
            (while (and (< end n) (= (aref text end) ?\s))
              (setq end (1+ end)))
            (cond
             ((or (= end n) (nl-llm-unicode-space-p (aref text end)))
              (when (< start i)
                (setq out (nconc out (list (substring text start i)))))
              (setq out (nconc out (list (substring text i end)))
                    i end start end))
             (t
              (when (< start i)
                (setq out (nconc out (list (substring text start i)))))
              (cond
               ((> (- end i) 1)
                (let ((last (1- end)))
                  (setq out (nconc out (list (substring text i last)))
                        start last i last)))
               ((or (nl-llm-unicode-letter-p (aref text end))
                    (and (nl-llm-vocab--zonos3-punct-p (aref text end))
                         (or (= (1+ end) n)
                             (not (nl-llm-vocab--zonos3-punct-p
                                   (aref text (1+ end)))))))
                (setq i end))
               (t
                (setq out (nconc out (list (substring text i end)))
                      i end start end)))))))
         (t (setq i (1+ i))))))
    (when (< start n)
      (setq out (nconc out (list (substring text start n)))))
    out))

(defun nl-llm-vocab--flint-cjk-p (c)
  "Return non-nil for the CJK ranges in the Flint regex."
  (or (and (<= #x4e00 c) (<= c #x9fa5))
      (and (<= #x3040 c) (<= c #x30ff))))

(defun nl-llm-vocab--flint-chunks (text)
  "Split TEXT into Flint CJK runs and its o200k word callbacks."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (if (nl-llm-vocab--flint-cjk-p (aref text i))
          (progn
            (when (< start i)
              (setq out (nconc (reverse (nl-llm-vocab--tekken-chunks
                                         (substring text start i) t t nil t)) out)))
            (let ((end (1+ i)))
              (while (and (< end n) (nl-llm-vocab--flint-cjk-p (aref text end)))
                (setq end (1+ end)))
              (push (substring text i end) out)
              (setq i end start end)))
        (setq i (1+ i))))
    (when (< start n)
      (setq out (nconc (reverse (nl-llm-vocab--tekken-chunks
                                 (substring text start n) t t nil t)) out)))
    (nreverse out)))

(defun nl-llm-vocab--kimi-k2-chunks (text)
  "Split TEXT into Kimi K2 Han runs and o200k-style word chunks."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (if (nl-llm-vocab--han-p (aref text i))
          (progn
            (when (< start i)
              (setq out (nconc (reverse (nl-llm-vocab--tekken-chunks
                                         (substring text start i) t t nil nil t)) out)))
            (let ((end (1+ i)))
              (while (and (< end n) (nl-llm-vocab--han-p (aref text end)))
                (setq end (1+ end)))
              (push (substring text i end) out)
              (setq i end start end)))
        (setq i (1+ i))))
    (when (< start n)
      (setq out (nconc (reverse (nl-llm-vocab--tekken-chunks
                                 (substring text start n) t t nil nil t)) out)))
    (nreverse out)))

(defun nl-llm-vocab--youtu-class (c previous)
  "Return the b13726 Youtu script class for C, using PREVIOUS for tone marks."
  (cond
   ((< c #x1100) 0)
   ((memq c '(#x302e #x302f)) (if (= previous 2) 2 1))
   ((or (and (<= #xac00 c) (<= c #xd7a3))
        (and (<= #x1100 c) (<= c #x11ff))
        (and (<= #x3131 c) (<= c #x318e))
        (and (<= #x3200 c) (<= c #x321e))
        (and (<= #x3260 c) (<= c #x327e))
        (and (<= #xa960 c) (<= c #xa97c))
        (and (<= #xd7b0 c) (<= c #xd7c6))
        (and (<= #xd7cb c) (<= c #xd7fb))
        (and (<= #xffa0 c) (<= c #xffbe))
        (and (<= #xffc2 c) (<= c #xffc7))
        (and (<= #xffca c) (<= c #xffcf))
        (and (<= #xffd2 c) (<= c #xffd7))
        (and (<= #xffda c) (<= c #xffdc))) 1)
   ((or (memq c '(#xff01 #x2026 #x201c #x201d #x2018 #x2019 #x2014
                  #xff1a #xff1b #xff0c))
        (and (<= #x3001 c) (<= c #x303f))
        (and (<= #xfe30 c) (<= c #xfe4f))) 2)
   ((and (<= #x3105 c) (<= c #x312f)) 3)
   ((or (and (<= #x4e00 c) (<= c #x9fa5))
        (and (<= #x3040 c) (<= c #x309f))
        (and (<= #x30a0 c) (<= c #x30ff))) 4)
   (t 0)))

(defun nl-llm-vocab--youtu-chunks (text)
  "Split TEXT with Youtu's script-class pass and o200k second pass."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (let ((class (nl-llm-vocab--youtu-class (aref text i) 0)))
        (if (= class 0)
            (setq i (1+ i))
          (when (< start i)
            (setq out (nconc (reverse (nl-llm-vocab--tekken-chunks
                                       (substring text start i) nil t nil nil t)) out)))
          (let ((end (1+ i)))
            (while (and (< end n)
                        (= class (nl-llm-vocab--youtu-class (aref text end) class)))
              (setq end (1+ end)))
            (push (substring text i end) out)
            (setq i end start end)))))
    (when (< start n)
      (setq out (nconc (reverse (nl-llm-vocab--tekken-chunks
                                 (substring text start n) nil t nil nil t)) out)))
    (nreverse out)))

(defun nl-llm-vocab--raon-cjk-p (c)
  "Return non-nil when C is in Raon's explicit CJK ranges."
  (or (and (<= #x4e00 c) (<= c #x9fa5))
      (and (<= #x3040 c) (<= c #x30ff))))

(defun nl-llm-vocab--raon-letter-p (c)
  "Return non-nil when C is a Raon non-CJK letter."
  (and (nl-llm-unicode-letter-p c) (not (nl-llm-vocab--raon-cjk-p c))))

(defun nl-llm-vocab--raon-punct-p (c)
  "Return non-nil when C is neither whitespace, letter, nor number."
  (and (not (nl-llm-unicode-space-p c))
       (not (nl-llm-unicode-letter-p c))
       (not (nl-llm-unicode-digit-p c))))

(defun nl-llm-vocab--raon-chunks (text)
  "Split NFC-normalized TEXT with b13726 Raon pre-tokenizer callbacks."
  (setq text (ucs-normalize-NFC-string text))
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let* ((c (aref text i))
             (p (if (and (= c ?\s) (< (1+ i) n)) (1+ i) i))
             (next p))
        (cond
         ((and (< p n) (nl-llm-vocab--raon-cjk-p (aref text p)))
          (setq next (1+ p))
          (while (and (< next n) (nl-llm-vocab--raon-cjk-p (aref text next)))
            (setq next (1+ next))))
         ((and (< p n) (nl-llm-vocab--raon-letter-p (aref text p)))
          (setq next p)
          (while (and (< next n) (nl-llm-vocab--raon-letter-p (aref text next)))
            (setq next (1+ next))
            (while (and (< next n) (nl-llm-unicode-mark-p (aref text next)))
              (setq next (1+ next)))
            (when (and (< (1+ next) n) (= (aref text next) ?\s)
                       (nl-llm-vocab--raon-letter-p (aref text (1+ next))))
              (setq next (1+ next)))))
         ((nl-llm-unicode-digit-p c)
          (setq next (1+ i))
          (while (and (< next n) (nl-llm-unicode-digit-p (aref text next)))
            (setq next (1+ next)))
          (let ((rem (% (- next i) 3)))
            (setq next (+ i (if (= rem 0) 3 rem)))))
         ((nl-llm-vocab--raon-punct-p (aref text p))
          (setq next (1+ p))
          (while (and (< next n) (nl-llm-vocab--raon-punct-p (aref text next)))
            (setq next (1+ next)))
          (while (and (< next n) (memq (aref text next) '(?\r ?\n ?/)))
            (setq next (1+ next)))
          (when (= p i) (setq p i)))
         ((nl-llm-unicode-space-p c)
          (setq next (1+ i))
          (while (and (< next n) (nl-llm-unicode-space-p (aref text next)))
            (setq next (1+ next)))
          (let ((last-newline nil) (j i))
            (while (< j next)
              (when (memq (aref text j) '(?\r ?\n)) (setq last-newline (1+ j)))
              (setq j (1+ j)))
            (cond (last-newline (setq next last-newline))
                  ((and (> (- next i) 1) (< next n))
                   (setq next (1- next))))))
         (t (setq next (1+ i) p i)))
        (when (<= next i) (setq next (1+ i)))
        (push (substring text i next) out)
        (setq i next)))
    (nreverse out)))

(defun nl-llm-vocab--spark2-5-chunks (text)
  "Split TEXT with the b13726 Spark2.5 callbacks, including final num1."
  (let (out)
    (dolist (chunk (nl-llm-vocab--deepseek3-chunks text t))
      (if (and (> (length chunk) 0)
               (cl-every #'nl-llm-unicode-digit-p (string-to-list chunk)))
          (mapc (lambda (digit) (push (char-to-string digit) out))
                (string-to-list chunk))
        (push chunk out)))
    (nreverse out)))

(defun nl-llm-vocab--poro-chunks (text &optional viking)
  "Split TEXT with the b13726 Poro/Bloom/GPT-3 Finnish callback.
When VIKING is non-nil, apply its final single-digit callback too."
  (let ((i 0) (pending 0) (n (length text)) out)
    (while (< i n)
      (let ((start i) (j i))
        (when (= (aref text j) ?\s) (setq j (1+ j)))
        (when (and (< j n)
                   (not (nl-llm-unicode-space-p (aref text j)))
                   (not (memq (aref text j)
                              '(?\( ?| ?. ?, ?! ?? #x2026 #x3002 #xff0c
                                 #x3001 #x0964 #x06d4 #x060c ?\)))))
          (setq j (1+ j))
          (while (and (< j n)
                      (not (nl-llm-unicode-space-p (aref text j)))
                      (not (memq (aref text j)
                                 '(?\( ?| ?. ?, ?! ?? #x2026 #x3002 #xff0c
                                    #x3001 #x0964 #x06d4 #x060c ?\)))))
            (setq j (1+ j)))
          (when (< pending start) (push (substring text pending start) out))
          (push (substring text start j) out)
          (setq pending j i j))
        (when (= i start) (setq i (1+ i)))))
    (when (< pending n) (push (substring text pending n) out))
    (setq out (nreverse out))
    (if viking
        (let (digits)
          (dolist (chunk out)
            (let ((at 0) (start 0) (len (length chunk)))
              (while (< at len)
                (when (nl-llm-unicode-digit-p (aref chunk at))
                  (when (< start at) (push (substring chunk start at) digits))
                  (push (char-to-string (aref chunk at)) digits)
                  (setq start (1+ at)))
                (setq at (1+ at)))
              (when (< start len) (push (substring chunk start len) digits))))
          (nreverse digits))
      out)))

(defun nl-llm-vocab--newline-chunks (text)
  "Split TEXT into non-newline and consecutive newline runs."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (if (= (aref text i) ?\n)
          (progn
            (when (< start i) (push (substring text start i) out))
            (setq start i)
            (while (and (< i n) (= (aref text i) ?\n))
              (setq i (1+ i)))
            (push (substring text start i) out)
            (setq start i))
        (setq i (1+ i))))
    (when (< start n) (push (substring text start n) out))
    (nreverse out)))

(defun nl-llm-vocab--superbpe-chunks (text)
  "Split TEXT with SuperBPE's number-run and decimal lookahead passes."
  (let ((i 0) (start 0) (n (length text)) out)
    (while (< i n)
      (if (nl-llm-unicode-digit-p (aref text i))
          (let ((run-start i))
            (while (and (< i n) (nl-llm-unicode-digit-p (aref text i)))
              (setq i (1+ i)))
            (when (< start run-start)
              (push (substring text start run-start) out))
            (let ((chunk-start run-start) (j run-start))
              (while (< j i)
                (if (nl-llm-unicode-decimal-p (aref text j))
                    (let ((decimal-end j))
                      (while (and (< decimal-end i)
                                  (nl-llm-unicode-decimal-p (aref text decimal-end)))
                        (setq decimal-end (1+ decimal-end)))
                      (let ((boundary (+ j (mod (- decimal-end j) 3))))
                        (while (< boundary decimal-end)
                          (when (> boundary chunk-start)
                            (push (substring text chunk-start boundary) out)
                            (setq chunk-start boundary))
                          (setq boundary (+ boundary 3))))
                      (setq j decimal-end))
                  (setq j (1+ j))))
              (when (< chunk-start i) (push (substring text chunk-start i) out)))
            (setq start i))
        (setq i (1+ i))))
    (when (< start n) (push (substring text start n) out))
    (nreverse out)))

(defun nl-llm-vocab--chameleon-special-end (text i)
  "Return the end of a valid Chameleon IMGIMG form at I."
  (let ((n (length text)))
    (and (<= (+ i 7) n)
           (string= (substring text i (+ i 6)) "IMGIMG")
      (let ((j (+ i 6)))
        (while (and (< j n) (< (- j (+ i 6)) 4)
                    (<= ?A (aref text j) ?I))
          (setq j (1+ j)))
        (and (> j (+ i 6)) (< j n) (= (aref text j) ?Z) (1+ j))))))

(defun nl-llm-vocab--chameleon-chunks (text)
  "Split TEXT with the Chameleon regexes from llama.cpp b13726."
  (let ((i 0) (n (length text)) out)
    (while (< i n)
      (let ((start i) (c (aref text i))
            (special-end (nl-llm-vocab--chameleon-special-end text i)))
        (cond
         (special-end nil)
         ((or (= c ?\t) (= c ?\n)) (setq special-end (1+ i)))
         ((and (= c ?\s) (<= (+ i 2) n)
               (= (aref text (1+ i)) ?\s))
          (setq special-end (if (and (<= (+ i 4) n)
                                     (= (aref text (+ i 2)) ?\s)
                                     (= (aref text (+ i 3)) ?\s))
                                (+ i 4) (+ i 2))))
         ((nl-llm-unicode-digit-p c) (setq special-end (1+ i)))
         ((or (nl-llm-unicode-punct-p c)
              (and (<= 33 c 47) (not (<= ?0 c ?9)))
              (<= 58 c 64) (<= 91 c 96) (<= 123 c 126))
          (setq special-end (1+ i))))
        (if special-end
            (progn (push (substring text start special-end) out)
                   (setq i special-end))
          (setq i (1+ i))
          (while (and (< i n)
                      (let ((d (aref text i)))
                        (not (or (= d ?\t) (= d ?\n)
                                 (nl-llm-unicode-digit-p d)
                                 (nl-llm-unicode-punct-p d)
                                 (and (= d ?\s) (< (1+ i) n)
                                      (= (aref text (1+ i)) ?\s))
                                 (nl-llm-vocab--chameleon-special-end text i)
                                 (<= 33 d 47) (<= 58 d 64)
                                 (<= 91 d 96) (<= 123 d 126)))))
            (setq i (1+ i)))
          (setq out (nconc (reverse
                            (nl-llm-vocab--gpt2-chunks
                             (substring text start i))) out)))))
    (nreverse out)))

(defun nl-llm-vocab--tiny-decimal-run-p (text start)
  "Return non-nil when TEXT at START begins a Tiny Aya decimal run.
The first Tiny Aya regex requires the decimal run to end at a word boundary."
  (let ((end start) (n (length text)))
    (while (and (< end n) (nl-llm-unicode-decimal-p (aref text end)))
      (setq end (1+ end)))
    (and (> end start)
         (or (= end n)
             (let ((next (aref text end)))
               (not (or (nl-llm-unicode-letter-p next)
                        (nl-llm-unicode-mark-p next)
                        (nl-llm-unicode-digit-p next)
                        (= next ?_))))))))

(defun nl-llm-vocab--tekken-chunks
    (text &optional num3 o200k tiny flint combined-number)
  "Split TEXT with Tekken rules; COMBINED-NUMBER selects GPT-4o spaces."
  (let ((i 0) (n (length text)) out)
    (cl-labels ((letter (c) (nl-llm-unicode-letter-p c))
                (mark (c) (nl-llm-unicode-mark-p c))
                (upper (c)
                 (or (mark c)
                     (and (letter c)
                          (let ((s (char-to-string c)))
                            (or (= c (aref (upcase s) 0))
                                (/= c (aref (downcase s) 0)))))))
                (lower (c)
                 (or (mark c)
                     (and (letter c)
                          (= c (aref (downcase (char-to-string c)) 0))))))
      (while (< i n)
        (let* ((start i) (c (aref text i))
               (prefix-end (if (and (/= c ?\r) (/= c ?\n)
                                    (not (letter c))
                                    (not (nl-llm-unicode-digit-p c)))
                               (1+ i) i))
               (j prefix-end) (upper-end nil) (end nil))
          (while (and (< j n) (upper (aref text j)))
            (setq j (1+ j)))
          (setq upper-end j)
          (if (and (< j n) (lower (aref text j)))
              (progn
                (setq j (1+ j))
                (while (and (< j n) (lower (aref text j)))
                  (setq j (1+ j)))
                (setq end j))
            (when (> upper-end prefix-end) (setq end upper-end)))
          (when (and end o200k (< end n) (= (aref text end) ?'))
            (let ((tail (substring text end (min n (+ end 4)))) suffix)
              (dolist (candidate '("re" "ve" "ll" "s" "t" "m" "d"))
                (when (and (null suffix) (<= (1+ (length candidate))
                                              (length tail))
                           (equal candidate
                                  (downcase (substring tail 1
                                                       (1+ (length candidate))))))
                  (setq suffix candidate)))
              (when suffix (setq end (+ end 1 (length suffix))))))
          (cond
           (end (setq i end) (push (substring text start i) out))
           ((nl-llm-unicode-digit-p c)
            (let ((run-end (1+ i)))
              (while (and (< run-end n)
                          (nl-llm-unicode-digit-p (aref text run-end)))
                (setq run-end (1+ run-end)))
              (if num3
                (let* ((all-decimal (and tiny
                                         (cl-loop for k from start below run-end
                                                  always (nl-llm-unicode-decimal-p
                                                          (aref text k)))))
                       (after-word (and (< run-end n)
                                        (let ((next (aref text run-end)))
                                          (or (letter next) (mark next)
                                              (nl-llm-unicode-digit-p next)
                                              (= next ?_)))))
                       (right (or (not o200k)
                                  (and all-decimal (not after-word))))
                       (first (mod (- run-end start) 3)))
                  (when (= first 0) (setq first (min 3 (- run-end start))))
                  (if (not right)
                      (while (< start run-end)
                        (let ((end (min run-end (+ start 3))))
                          (push (substring text start end) out)
                          (setq start end)))
                    (push (substring text start (+ start first)) out)
                    (setq start (+ start first))
                    (while (< start run-end)
                      (push (substring text start (+ start 3)) out)
                      (setq start (+ start 3)))))
                (while (< i run-end)
                  (push (substring text i (1+ i)) out)
                  (setq i (1+ i))))
              (setq i run-end)))
           ((let ((j (if (and (= c ?\s) (< (1+ i) n)) (1+ i) i)))
              (and (< j n) (not (nl-llm-unicode-space-p (aref text j)))
                   (if flint
                       (or (nl-llm-unicode-punct-p (aref text j))
                           (nl-llm-unicode-symbol-p (aref text j)))
                     (and (not (letter (aref text j)))
                          (not (nl-llm-unicode-digit-p (aref text j)))))))
            (when (= c ?\s) (setq i (1+ i)))
            (while (and (< i n) (not (nl-llm-unicode-space-p (aref text i)))
                        (if flint
                            (or (nl-llm-unicode-punct-p (aref text i))
                                (nl-llm-unicode-symbol-p (aref text i)))
                          (and (not (letter (aref text i)))
                               (not (nl-llm-unicode-digit-p (aref text i))))))
              (setq i (1+ i)))
            (while (and (< i n) (or (= (aref text i) ?\r)
                                    (= (aref text i) ?\n)
                                    (= (aref text i) ?/)))
              (setq i (1+ i)))
            (push (substring text start i) out))
           (t
            (let ((j i) (newline-end nil))
              (while (and (< j n) (nl-llm-unicode-space-p (aref text j)))
                (setq j (1+ j)))
              (let ((k j))
                (while (and (> k i)
                            (not (memq (aref text (1- k)) '(?\r ?\n))))
                  (setq k (1- k)))
                (when (> k i) (setq newline-end k)))
              ;; The next non-space, non-number can take one ASCII space as
              ;; the optional prefix of a word or punctuation alternative.
              (setq i (or newline-end
                          (if (and (> (- j i) 1) (< j n)
                                   (or combined-number
                                       (not (if tiny
                                                (nl-llm-vocab--tiny-decimal-run-p
                                                 text j)
                                              (nl-llm-unicode-digit-p
                                               (aref text j))))))
                              (1- j) j)))
              (when (= i start) (setq i (1+ i)))
              (push (substring text start i) out))))))
      (nreverse out))))

(defun nl-llm-vocab--tiny-aya-chunks (text)
  "Apply Tiny Aya's decimal num3 pass, then its o200k regex pass."
  (let ((i 0) (pending 0) (n (length text)) decimal-pieces)
    (while (< i n)
      (if (nl-llm-unicode-decimal-p (aref text i))
          (let ((end (1+ i)))
            (while (and (< end n)
                        (nl-llm-unicode-decimal-p (aref text end)))
              (setq end (1+ end)))
            (if (or (= end n)
                    (let ((next (aref text end)))
                      (not (or (nl-llm-unicode-letter-p next)
                               (nl-llm-unicode-mark-p next)
                               (nl-llm-unicode-digit-p next)
                               (= next ?_)))))
                (progn
                  (when (< pending i)
                    (push (substring text pending i) decimal-pieces))
                  (let* ((length (- end i)) (first (mod length 3)))
                    (when (= first 0) (setq first (min 3 length)))
                    (push (substring text i (+ i first)) decimal-pieces)
                    (setq i (+ i first))
                    (while (< i end)
                      (push (substring text i (+ i 3)) decimal-pieces)
                      (setq i (+ i 3))))
                  (setq pending end))
              (setq i end)))
        (setq i (1+ i))))
    (when (< pending n) (push (substring text pending n) decimal-pieces))
    (let (chunks)
      (dolist (piece (nreverse decimal-pieces))
        (setq chunks (nconc chunks
                            (nl-llm-vocab--tekken-chunks piece t t t))))
      chunks)))

(defun nl-llm-vocab--bpe-generic (v text &optional unknown-token)
  "Apply ranked adjacent merges to TEXT and return ids.
When UNKNOWN-TOKEN is non-nil, retain one -1 for each unrecognized final symbol."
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
    (cl-labels
        ((add-pair (left right)
           (when (and left right)
             (let ((rank (gethash (cons (aref nodes left) (aref nodes right))
                                  (nl-llm-vocab-pair-ranks v))))
               (when rank
                 (setq hsize
                       (nl-llm-vocab--heap-put
                        heap hsize
                        (vector rank left right (aref version left)
                                (aref version right)))))))))
      (setq i 0)
      (while (< (1+ i) n) (add-pair i (1+ i)) (setq i (1+ i)))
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
            (add-pair (aref prev left) left)
            (add-pair left (aref next left))))))
    (setq i 0)
    (while (and (< i n) (aref prev i)) (setq i (1+ i)))
    (while (and i (< i n))
      (let* ((p (aref nodes i)) (id (nl-llm-vocab--id v p)))
        (if id
            (push id out)
          (if unknown-token
              (push -1 out)
            (let ((b (nl-llm-vocab--bytes p)))
              (dotimes (j (length b))
                (let ((byte-id
                       (if (nl-llm-vocab-byte-encode v)
                           ;; llama.cpp looks up each byte of the encoded BPE
                           ;; piece as a one-byte token string.  It does not
                           ;; use the <0xXX> fallback table on byte-encoded
                           ;; vocabularies.
                           (nl-llm-vocab--id v (unibyte-string (aref b j)))
                         (nl-llm-vocab--id
                          v (format "<0x%02X>" (aref b j))))))
                  ;; b13726 skips bytes absent from the model's fallback table.
                  (when byte-id (push byte-id out)))))))
        (setq i (aref next i))))
    (nreverse out)))

(defun nl-llm-vocab--bpe-repeated-pair-run (v text unknown-token)
  "Return a proven fast BPE result for a long repeated two-byte pattern."
  (let ((n (length text)))
    (when (and (not unknown-token) (nl-llm-vocab-byte-encode v) (>= n 1024)
               (= (mod n 2) 0) (<= (aref text 0) 127) (<= (aref text 1) 127))
      (let ((first (aref text 0)) (second (aref text 1)) (i 2) (same t))
        (while (and same (< i n))
          (unless (= (aref text i) (if (= (mod i 2) 0) first second))
            (setq same nil))
          (setq i (1+ i)))
        (when same
          (let* ((one (nl-llm-vocab--direct-id v (char-to-string first)))
                 (two (nl-llm-vocab--direct-id v (char-to-string second)))
                 (unit (nl-llm-vocab--direct-id v (substring text 0 2)))
                 (width (length (nl-llm-vocab-pieces v)))
                 (ranks (nl-llm-vocab-pair-ranks v))
                 (pair (and one two (gethash (+ (* one width) two) ranks)))
                 (safe (and one two unit pair (= unit (cdr pair)))))
            (when safe
              (dolist (left (list one two unit))
                (dolist (right (list one two unit))
                  (let ((entry (gethash (+ (* left width) right) ranks)))
                    (when (and entry
                               (not (and (= left one) (= right two)))
                               (or (and (= left unit) (= right unit))
                                   (<= (car entry) (car pair))))
                      (setq safe nil))))))
            (when safe (make-list (/ n 2) unit))))))))

(defun nl-llm-vocab--bpe-repeated-run (v text unknown-token)
  "Return a proven fast BPE result for a long repeated-character TEXT."
  (let ((n (length text)))
    (when (and (not unknown-token) (nl-llm-vocab-byte-encode v) (>= n 1024)
               (<= (aref text 0) 127))
      (let ((char (aref text 0)) (i 1) (same t))
        (while (and same (< i n))
          (unless (= char (aref text i)) (setq same nil))
          (setq i (1+ i)))
        (when same
          (let* ((one-text (char-to-string char))
                 (two-text (make-string 2 char))
                 (three-text (make-string 3 char))
                 (four-text (make-string 4 char))
                 (one (nl-llm-vocab--direct-id v one-text))
                 (two (nl-llm-vocab--direct-id v two-text))
                 (three (nl-llm-vocab--direct-id v three-text))
                 (four (nl-llm-vocab--direct-id v four-text))
                 (ranks (nl-llm-vocab-pair-ranks v))
                 (one-pair (gethash (cons one-text one-text) ranks))
                 (two-pair (gethash (cons two-text two-text) ranks))
                 (two-one (gethash (cons two-text one-text) ranks))
                 (one-two (gethash (cons one-text two-text) ranks))
                 (safe (and one two four one-pair two-pair
                            (= two (nl-llm-vocab--direct-id v two-text))
                            (= four (nl-llm-vocab--direct-id v four-text))
                            (or (null two-one)
                                (> two-one (max one-pair two-pair)))
                            (or (null one-two)
                                (> one-two (max one-pair two-pair))))))
            (when (and safe
                       (not (gethash (cons four-text four-text) ranks))
                       (not (gethash (cons four-text one-text) ranks))
                       (not (gethash (cons one-text four-text) ranks))
                       (not (gethash (cons four-text two-text) ranks))
                       (not (gethash (cons two-text four-text) ranks))
                       (or (not two-one)
                           (and three (> two-one two-pair)
                                (not (gethash (cons four-text three-text) ranks))
                                (not (gethash (cons three-text four-text) ranks))))
                       (let ((tail (mod n 4)))
                         (or (= tail 0)
                             (and (or (= tail 1) two)
                                  (or (/= tail 3)
                                      (and two-one three))))))
              (append (make-list (/ n 4) four)
                      (pcase (mod n 4)
                        (0 nil) (1 (list one)) (2 (list two))
                        (_ (if two-one (list three) (list two one))))))))))))

(defun nl-llm-vocab--bpe (v text &optional unknown-token)
  "Apply ranked adjacent merges to TEXT and return ids."
  (or (nl-llm-vocab--bpe-repeated-run v text unknown-token)
      (nl-llm-vocab--bpe-generic v text unknown-token)))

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
      (let* ((marker (and (< (1+ char-pos) (length input))
                          (= (aref input char-pos) nl-llm-vocab--ugm-invalid-marker)
                          (aref input (1+ char-pos))))
             (invalid-byte (and marker
                                (<= nl-llm-vocab--ugm-invalid-marker marker)
                                (< marker (+ nl-llm-vocab--ugm-invalid-marker 256))))
             (escaped-marker (and marker
                                  (= marker nl-llm-vocab--ugm-invalid-marker)))
             (user-end (unless invalid-byte
                         (nl-llm-vocab--ugm-user-prefix v input char-pos)))
             (mapped (unless (or user-end invalid-byte escaped-marker)
                       (nl-llm-vocab--ugm-map-prefix v bytes i)))
             (first (aref bytes i))
             (count (cond
                     (invalid-byte (+ (length (nl-llm-vocab--bytes
                                                (char-to-string
                                                 nl-llm-vocab--ugm-invalid-marker)))
                                      (length (nl-llm-vocab--bytes
                                               (char-to-string marker)))))
                     (escaped-marker (* 2 (length (nl-llm-vocab--bytes
                                                    (char-to-string
                                                     nl-llm-vocab--ugm-invalid-marker)))))
                     (user-end
                        (length (nl-llm-vocab--bytes
                                 (substring input char-pos user-end))))
                     (mapped (cdr mapped))
                     (t
                        (cond ((< first #x80) 1) ((< first #xe0) 2)
                              ((< first #xf0) 3) (t 4)))))
             (piece (cond
                     (invalid-byte (char-to-string #xfffd))
                     (escaped-marker (char-to-string nl-llm-vocab--ugm-invalid-marker))
                     (user-end (substring input char-pos user-end))
                     (mapped (car mapped))
                     (t
                      (decode-coding-string (substring bytes i (+ i count)) 'utf-8-unix t)))))
        (push piece mapped-parts)
        (setq char-pos
              (+ char-pos (cond (invalid-byte 2) (escaped-marker 2)
                                (user-end (- user-end char-pos))
                                (t (if (and (<= #xd800 (aref input char-pos))
                                            (<= (aref input char-pos) #xdfff))
                                       1
                                     (length (decode-coding-string
                                              (substring bytes i (+ i count))
                                              'utf-8-unix t)))))))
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
    (let ((pos n) (previous-unknown nil) out)
      (while (> pos 0)
        (let* ((id (aref tokens pos)) (start (aref starts pos))
               (is-unknown (and id unknown (= id unknown))))
          (unless (and id start) (error "UGM has no path at character %d" pos))
          (if (and is-unknown previous-unknown)
              nil
            (push id out))
          (setq previous-unknown is-unknown)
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

(defun nl-llm-vocab--escape-space-bytes (text)
  "Replace ASCII spaces in TEXT with metaspace while preserving raw bytes."
  (let* ((bytes (nl-llm-vocab--bytes text))
         (metaspace (nl-llm-vocab--bytes "▁"))
         (i 0) (start 0) (n (length bytes)) parts)
    (while (< i n)
      (if (= (aref bytes i) 32)
          (progn
            (when (< start i) (push (substring bytes start i) parts))
            (push metaspace parts)
            (setq i (1+ i) start i))
        (setq i (1+ i))))
    (when (< start n) (push (substring bytes start n) parts))
    (apply #'concat (nreverse parts))))

(defun nl-llm-vocab--spm-symbols (text)
  "Split TEXT into raw symbols using b13726 unicode_len_utf8."
  (let* ((bytes (nl-llm-vocab--escape-space-bytes text))
         (n (length bytes)) (i 0) parts)
    (while (< i n)
      (let* ((lead (aref bytes i))
             (width (aref [1 1 1 1 1 1 1 1 1 1 1 1 2 2 3 4]
                          (ash lead -4)))
             (end (min n (+ i width))))
        (push (substring bytes i end) parts)
        (setq i end)))
    (nreverse parts)))

(defun nl-llm-vocab--spm-id (v bytes)
  "Return V's token id for valid UTF-8 BYTES, or nil."
  (let ((text (nl-llm-vocab--decode-utf8-replacement bytes)))
    (when (equal bytes (nl-llm-vocab--bytes text))
      (nl-llm-vocab--id v text))))

(defun nl-llm-vocab--spm (v text)
  "Encode normalized SPM TEXT by b13726 score-priority merges."
  (let* ((parts (nl-llm-vocab--spm-symbols text))
         (n (length parts)) (texts (vconcat parts))
         (prev (make-vector n nil)) (next (make-vector n nil))
         (alive (make-vector n t)) (heap (make-vector (max 1 (* 3 n)) nil))
         (size 0) (i 0) out)
    (dotimes (k n)
      (aset prev k (and (> k 0) (1- k)))
      (aset next k (and (< k (1- n)) (1+ k))))
    (cl-labels
        ((add-pair (left right)
           (when (and left right (aref alive left) (aref alive right))
             (let* ((text (concat (aref texts left) (aref texts right)))
                    (id (nl-llm-vocab--spm-id v text)))
               (when (and id (nl-llm-vocab-scores v)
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
             (id (nl-llm-vocab--spm-id v text)))
        (if id (push id out)
          (let ((bytes (nl-llm-vocab--bytes (aref texts i))))
            (dotimes (j (length bytes))
              (let ((byte-id (aref (nl-llm-vocab-byte-ids v) (aref bytes j))))
                (when byte-id (push byte-id out)))))))
      (setq i (or (aref next i) n)))
    (nreverse out)))

(defun nl-llm-vocab--encode-gap (v text)
  "Encode ordinary, nonspecial TEXT for V."
  (when (equal (nl-llm-vocab-pre v) "soprano")
    (setq text (nl-llm-vocab--soprano-normalize text)))
  (when (nl-llm-vocab-escape-whitespaces v)
    (setq text (if (member (nl-llm-vocab-model v) '("llama" "llama-spm"))
                   (nl-llm-vocab--escape-space-bytes text)
                 (replace-regexp-in-string " " "▁" text t t))))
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
    (if (or (equal (nl-llm-vocab-model v) "gemma4")
            (member (nl-llm-vocab-pre v)
                    '("gemma4" "granite-embed-multi-311m"
                      "sarvam-moe" "domyn-small")))
        (nl-llm-vocab--gemma4 v text)
    (if (member (nl-llm-vocab-pre v) '("soprano" "whitespace"))
        (let (out)
          (dolist (chunk (if (equal (nl-llm-vocab-pre v) "soprano")
                             (nl-llm-vocab--soprano-chunks text)
                           (nl-llm-vocab--whitespace-chunks text)))
            (setq out (nconc out
                             (if (equal (nl-llm-vocab-pre v) "soprano")
                                 (nl-llm-vocab--bpe v chunk t)
                               (nl-llm-vocab--bpe v chunk)))))
          out)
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
    (if (member (nl-llm-vocab-pre v)
                '("llama3" "llama-v3" "falcon3" "falcon-h1" "bilge"
                  "midm-2.0" "jina-v5-nano" "lfm2" "glm4" "glm5"))
        (let (out)
          (dolist (chunk (nl-llm-vocab--llama3-chunks text))
            (let ((id (nl-llm-vocab--direct-id v chunk)))
              (setq out (nconc out (if id (list id) (nl-llm-vocab--bpe v chunk))))))
          out)
    (if (member (nl-llm-vocab-pre v) '("dbrx" "smaug-bpe" "chatglm-bpe"))
        (let (out)
          (dolist (chunk (nl-llm-vocab--llama3-chunks text))
            (setq out (nconc out (nl-llm-vocab--bpe v chunk))))
          out)
    (if (member (nl-llm-vocab-pre v)
                '("qwen2" "qwen35" "stablelm2" "hunyuan"
                  "solar-open" "grok-2" "deepseek-r1-qwen" "kormo"
                  "f2llmv2" "domyn-edge" "megrez" "qwen4"))
        (let (out)
          (dolist (chunk (nl-llm-vocab--qwen-chunks
                        text (member (nl-llm-vocab-pre v) '("qwen35" "qwen4"))))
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
                       '("deepseek-v3" "hunyuan-dense" "hy_v4" "joyai-llm"))
               (nl-llm-vocab--deepseek3-chunks text))
              ((equal (nl-llm-vocab-pre v) "spark2_5")
               (nl-llm-vocab--spark2-5-chunks text))
              ((equal (nl-llm-vocab-pre v) "afmoe")
               (nl-llm-vocab--afmoe-chunks text))
              ((equal (nl-llm-vocab-pre v) "laguna")
               (nl-llm-vocab--laguna-chunks text))
              ((equal (nl-llm-vocab-pre v) "k2-horizon")
               (nl-llm-vocab--qwen-chunks text t nil 3 t))
              ((equal (nl-llm-vocab-pre v) "zonos3")
               (nl-llm-vocab--zonos3-chunks text))
              ((equal (nl-llm-vocab-pre v) "flint")
               (nl-llm-vocab--flint-chunks text))
              ((equal (nl-llm-vocab-pre v) "kimi-k2")
               (nl-llm-vocab--kimi-k2-chunks text))
              ((equal (nl-llm-vocab-pre v) "youtu")
               (nl-llm-vocab--youtu-chunks text))
              ((equal (nl-llm-vocab-pre v) "raon")
               (nl-llm-vocab--raon-chunks text))
              ((member (nl-llm-vocab-pre v)
                       '("poro-chat" "bloom" "gpt3-finnish"))
               (nl-llm-vocab--poro-chunks text))
              ((equal (nl-llm-vocab-pre v) "viking")
               (nl-llm-vocab--poro-chunks text t))
              ((member (nl-llm-vocab-pre v)
                       '("sarvam-moe" "domyn-small" "mmbert"
                         "granite-embed-multi-311m"))
               (nl-llm-vocab--newline-chunks text))
              ((equal (nl-llm-vocab-pre v) "superbpe")
               (nl-llm-vocab--superbpe-chunks text))
              ((member (nl-llm-vocab-pre v)
                       '("bailingmoe" "bailingmoe2" "llada-moe"))
               (nl-llm-vocab--gpt2-chunks text nil t))
              ((equal (nl-llm-vocab-pre v) "seed-coder")
               (nl-llm-vocab--gpt2-chunks text nil nil t))
              ((equal (nl-llm-vocab-pre v) "ufakzeka")
               (nl-llm-vocab--qwen-chunks text nil t))
              ((member (nl-llm-vocab-pre v) '("tekken" "pixtral"
                                                "nemotron-3.5-embed"))
               (nl-llm-vocab--tekken-chunks text nil nil nil nil t))
              ((equal (nl-llm-vocab-pre v) "tekken-num3")
               (nl-llm-vocab--tekken-chunks text t nil nil nil t))
              ((member (nl-llm-vocab-pre v)
                       '("gpt-4o" "llama4" "kanana2" "talkie" "inkling2"
                         "minimax-m2" "granite-embed-multi-97m"))
               (nl-llm-vocab--tekken-chunks text t t nil nil t))
              ((member (nl-llm-vocab-pre v) '("tiny_aya" "cohere2moe"))
               (nl-llm-vocab--tiny-aya-chunks text))
              ((equal (nl-llm-vocab-pre v) "minicpm5")
               (nl-llm-vocab--gpt2-chunks text nil nil nil t))
              ((equal (nl-llm-vocab-pre v) "chameleon")
               (nl-llm-vocab--chameleon-chunks text))
              ((equal (nl-llm-vocab-pre v) "exaone-moe")
               (nl-llm-vocab--gpt2-chunks text nil nil t nil t))
              ((member (nl-llm-vocab-pre v)
                       '("gpt-2" "phi-2" "jina-es" "jina-de" "gigachat"
                         "jina-v2-es" "jina-v2-de" "a.x-4.0" "mellum"
                         "modern-bert" "mpt" "olmo" "jais" "trillion"
                         "granite-docling" "jina-v1-en" "jina-v2-code"
                         "roberta-bpe" "exaone4"))
               (nl-llm-vocab--gpt2-chunks text))
              ((member (nl-llm-vocab-pre v)
                       '("llama3" "llama-v3" "falcon3" "falcon-h1"
                         "midm-2.0" "jina-v5-nano" "lfm2" "glm4" "glm5"
                         "dbrx" "smaug-bpe" "chatglm-bpe"))
               (nl-llm-vocab--llama3-chunks text))
              ((equal (nl-llm-vocab-pre v) "jais-2")
               (nl-llm-vocab--llama3-chunks text t))
              ((member (nl-llm-vocab-pre v)
                       '("starcoder" "refact" "command-r" "smollm"
                         "codeshell" "exaone" "minerva-7b" "mellum2"
                         "qwen2" "qwen35" "stablelm2" "hunyuan"
                         "solar-open" "grok-2" "deepseek-r1-qwen" "kormo"
                         "f2llmv2" "domyn-edge" "megrez" "qwen4" "llama-bpe"))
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
    out))))))))))))))

;;;###autoload
(defun nl-llm-vocab-encode (v string &optional add-special parse-special)
  "Encode STRING with V and return a vector of token ids.
ADD-SPECIAL adds model BOS/EOS.  PARSE-SPECIAL recognizes special spellings."
  (let* ((model (nl-llm-vocab-model v))
         (spm (member model '("llama" "llama-spm")))
         (string (if (multibyte-string-p string) string
                   (let ((decoded (if (equal model "t5")
                                      (nl-llm-vocab--decode-utf8-ugm string)
                                    (nl-llm-vocab--decode-utf8-replacement string))))
                     (if (and spm
                              (not (equal string (nl-llm-vocab--bytes decoded))))
                         string
                       decoded))))
         (gc-cons-threshold (if (> (length string) 4096)
                                (max gc-cons-threshold (* 64 1024 1024))
                              gc-cons-threshold))
         (wpm (equal model "bert"))
         (bos (gethash "bos_token_id" (nl-llm-vocab-special-ids v)))
         (eos (gethash "eos_token_id" (nl-llm-vocab-special-ids v)))
         (sep (gethash "sep_token_id" (nl-llm-vocab-special-ids v)))
         (out nil))
    (when (and add-special (or wpm (nl-llm-vocab-add-bos v)) bos) (push bos out))
    (let ((prepend (nl-llm-vocab-add-space-prefix v))
          (prepend-first (equal (nl-llm-vocab-metaspace-prepend-scheme v) "first"))
          (first-raw t))
      (dolist (fragment (nl-llm-vocab--partition v string parse-special))
        (if (eq (car fragment) 'token)
            (push (cdr fragment) out)
          (let ((text (cdr fragment)))
            (when spm
              (setq text (nl-llm-vocab--escape-space-bytes text))
              (when (and prepend (or (not prepend-first)
                                     (not (string-prefix-p
                                           (nl-llm-vocab--bytes "▁") text))))
                (setq text (concat (nl-llm-vocab--bytes "▁") text)))
              (setq prepend (and (not prepend-first)
                                 (nl-llm-vocab-add-space-prefix v))))
            (when (and (equal (nl-llm-vocab-metaspace-prepend-scheme v) "first")
                       first-raw
                       (or (and spm (nl-llm-vocab-add-space-prefix v))
                           (and (not spm) (nl-llm-vocab-escape-whitespaces v)))
                       (not (string-prefix-p (if spm (nl-llm-vocab--bytes "▁") "▁") text)))
              (setq text (concat (if spm (nl-llm-vocab--bytes "▁") "▁") text)))
            (setq first-raw nil)
            (when (and (not spm) (nl-llm-vocab-escape-whitespaces v))
              (setq text (replace-regexp-in-string " " "▁" text t t)))
            (dolist (id (nl-llm-vocab--encode-gap v text)) (push id out))))))
    (setq out (nreverse out))
    (when (and add-special (nl-llm-vocab-add-eos v) eos)
      (setq out (append out (list eos))))
    (when (and add-special (or wpm (nl-llm-vocab-add-sep v)) sep)
      (setq out (append out (list sep))))
    (vconcat out)))

(defun nl-llm-vocab--token-to-piece-bytes (v id unparse-special &optional lstrip)
  "Render ID as bytes using b13726 token_to_piece rules."
  (let* ((attr (aref (nl-llm-vocab-attrs v) id))
         (bits (aref (nl-llm-vocab-attr-bits v) id))
         (text (aref (nl-llm-vocab-pieces v) id))
         (special (/= 0 (logand bits 6)))
         (raw (cond
               ((and special (not unparse-special)) (unibyte-string))
               ((or special (= attr 4)) (nl-llm-vocab--bytes text))
               ((= attr 6)
                (let ((byte (and (string-match "\\\`<0x\\([[:xdigit:]][[:xdigit:]]\\)>\\\'" text)
                                 (string-to-number (match-string 1 text) 16))))
                  (unless byte
                    (setq byte (cl-position id (nl-llm-vocab-byte-ids v))))
                  (if (numberp byte) (unibyte-string byte) (unibyte-string))))
               ((equal (nl-llm-vocab-model v) "rwkv")
                (nl-llm-vocab--rwkv-unescape text))
               ((equal (nl-llm-vocab-pre v) "soprano")
                (nl-llm-vocab--bytes text))
               ((and (member (nl-llm-vocab-model v)
                             '("gpt2" "hybriddna" "whitespace" "gemma4"))
                     (nl-llm-vocab-escape-whitespaces v))
                (nl-llm-vocab--bytes
                 (replace-regexp-in-string "▁" " " text t t)))
               ((and (member (nl-llm-vocab-model v)
                             '("gpt2" "hybriddna" "whitespace" "gemma4"))
                     (not (nl-llm-vocab-escape-whitespaces v)))
                (nl-llm-vocab--decode-text-bytes v text))
               ((or (member (nl-llm-vocab-model v) '("llama" "llama-spm" "t5" "bert"))
                    (member (nl-llm-vocab-model v) '("plamo2" "plamo3")))
                (nl-llm-vocab--bytes
                 (replace-regexp-in-string "▁" " " text t t)))
               (t (nl-llm-vocab--bytes text))))
         (skip (or lstrip 0)))
    (while (and (> skip 0) (> (length raw) 0) (= (aref raw 0) 32))
      (setq raw (substring raw 1) skip (1- skip)))
    raw))

(defun nl-llm-vocab--decode-text-bytes (v text)
  "Apply b13726 llama_decode_text to UTF-8 TEXT."
  (let ((decoded (decode-coding-string (nl-llm-vocab--bytes text) 'utf-8-unix t))
        (out (unibyte-string)))
    (dotimes (i (length decoded))
      (let* ((cpt (aref decoded i))
             (byte (gethash cpt (nl-llm-vocab-symbol-bytes v))))
        (setq out
              (concat out
                      (if byte
                          (unibyte-string byte)
                        (let ((encoded (nl-llm-vocab--bytes (char-to-string cpt)))
                              (hex ""))
                          (dotimes (j (length encoded))
                            (setq hex (concat hex (format "%02x" (aref encoded j)))))
                          (nl-llm-vocab--bytes
                           (concat "[UNK_BYTE_0x" hex text "]"))))))))
    out))

(defun nl-llm-vocab--detokenize-bytes (v ids remove-special unparse-special)
  "Detokenize IDS to bytes with b13726 REMOVE-SPECIAL and UNPARSE-SPECIAL."
  (let* ((count (length ids)) (start 0) (end count)
         (remove-space (nl-llm-vocab-add-space-prefix v))
         (first-space (and (member (nl-llm-vocab-model v) '("gpt2" "hybriddna" "whitespace" "gemma4" "llama" "llama-spm"))
                           (equal (nl-llm-vocab-metaspace-prepend-scheme v) "first")))
         (out (unibyte-string)))
    (when (and remove-special (nl-llm-vocab-add-bos v) (> count 0)
               (eql (aref ids 0) (gethash "bos_token_id" (nl-llm-vocab-special-ids v))))
      (setq start 1 remove-space nil))
    (when (and remove-special (nl-llm-vocab-add-eos v) (> end start)
               (eql (aref ids (1- end)) (gethash "eos_token_id" (nl-llm-vocab-special-ids v))))
      (setq end (1- end)))
    (let ((i start))
      (while (< i end)
        (let* ((id (aref ids i))
               (piece (nl-llm-vocab--token-to-piece-bytes
                       v id unparse-special (if (or remove-space first-space) 1 0)))
               (bits (aref (nl-llm-vocab-attr-bits v) id)))
          (setq out (concat out piece) remove-space nil)
          (when (or unparse-special (= 0 (logand bits 6))) (setq first-space nil)))
        (setq i (1+ i))))
    (when (nl-llm-vocab-clean-spaces v)
      (setq out (nl-llm-vocab--clean-spaces-bytes out)))
    out))

(defun nl-llm-vocab--clean-spaces-bytes (bytes)
  "Apply llama.cpp clean_spaces passes to BYTES."
  (let* ((bytes (nl-llm-vocab--bytes bytes))
         (n (length bytes)) (first (encode-coding-string (make-string n 0) 'utf-8-unix t))
         (length1 0) (i 0))
    (while (< i n)
      (let ((byte (aref bytes i)))
        (when (and (> length1 0) (= (aref first (1- length1)) 32)
                   (memq byte '(?! ?? ?. ?,)))
          (setq length1 (1- length1)))
        (aset first length1 byte)
        (setq length1 (1+ length1) i (1+ i))))
    (setq n length1)
    (let ((second (encode-coding-string (make-string n 0) 'utf-8-unix t)) (length2 0))
      (setq i 0)
      (while (< i n)
        (if (and (< (+ i 2) n) (= (aref first i) 32)
                 (= (aref first (1+ i)) 39) (= (aref first (+ i 2)) 32))
            (progn (aset second length2 39) (setq length2 (1+ length2) i (+ i 3)))
          (aset second length2 (aref first i))
          (setq length2 (1+ length2) i (1+ i))))
      (let ((third (encode-coding-string (make-string length2 0) 'utf-8-unix t)) (length3 0))
        (setq i 0)
        (while (< i length2)
          (when (and (< (1+ i) length2) (= (aref second i) 32)
                     (= (aref second (1+ i)) 39)
                     (or (and (< (+ i 2) length2)
                              (memq (aref second (+ i 2)) '(?s ?m)))
                         (and (< (+ i 3) length2)
                              (or (and (= (aref second (+ i 2)) ?r)
                                       (= (aref second (+ i 3)) ?e))
                                  (and (= (aref second (+ i 2)) ?v)
                                       (= (aref second (+ i 3)) ?e))))))
            (setq i (1+ i)))
          (aset third length3 (aref second i))
          (setq length3 (1+ length3) i (1+ i)))
        (substring third 0 length3)))))

;;;###autoload
(defun nl-llm-vocab-decode (v ids &optional remove-special unparse-special)
  "Decode vector IDS using V.  REMOVE-SPECIAL and UNPARSE-SPECIAL follow b13726."
  (decode-coding-string
   (nl-llm-vocab--detokenize-bytes v ids remove-special unparse-special) 'utf-8-unix t))

;;;###autoload
(defun nl-llm-vocab-stream (v)
  "Return an incremental decoder closure for V.
Call it with an id vector; call with nil once at end to flush pending bytes."
  (let ((pending (unibyte-string)))
    (lambda (&optional ids)
      (let* ((bytes (concat pending (if ids (nl-llm-vocab--detokenize-bytes v ids nil nil) "")))
             (n (length bytes)))
        (if (null ids)
            (prog1 (decode-coding-string bytes 'utf-8-unix t)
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
            (decode-coding-string (substring bytes 0 cut) 'utf-8-unix t)))))))

(provide 'nl-llm-vocab)
;;; nl-llm-vocab.el ends here
