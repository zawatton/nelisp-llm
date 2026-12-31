;;; quantize.el --- GGUF quantization option helpers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Code:

(require 'cl-lib)
(require 'nl-llm-ggml-types)
(require 'nl-llm-quantize)

(defvar nl-llm-quantize--quantized-types)

(defconst nl-llm-quantize--ftypes
  '(("Q1_0" 40 q1_0) ("Q2_0" 41 q2_0) ("Q4_0" 2 q4_0)
    ("Q4_1" 3 q4_1) ("MXFP4_MOE" 38 mxfp4) ("Q5_0" 8 q5_0)
    ("Q5_1" 9 q5_1) ("IQ2_XXS" 19 iq2_xxs) ("IQ2_XS" 20 iq2_xs)
    ("IQ2_S" 28 iq2_xs) ("IQ2_M" 29 iq2_s) ("IQ1_S" 24 iq1_s)
    ("IQ1_M" 31 iq1_m) ("TQ1_0" 36 tq1_0) ("TQ2_0" 37 tq2_0)
    ("PTQ1_0" 143 ptq1_0) ("Q2_K" 10 q2_K) ("Q2_K_S" 21 q2_K)
    ("IQ3_XXS" 23 iq3_xxs) ("IQ3_S" 26 iq3_s) ("IQ3_M" 27 iq3_s)
    ("Q3_K" 12 q3_K) ("IQ3_XS" 22 iq3_s) ("Q3_K_S" 11 q3_K)
    ("Q3_K_M" 12 q3_K) ("Q3_K_L" 13 q3_K) ("IQ4_NL" 25 iq4_nl)
    ("IQ4_XS" 30 iq4_xs) ("Q4_K" 15 q4_K) ("Q4_K_S" 14 q4_K)
    ("Q4_K_M" 15 q4_K) ("Q5_K" 17 q5_K) ("Q5_K_S" 16 q5_K)
    ("Q5_K_M" 17 q5_K) ("Q6_K" 18 q6_K) ("Q8_0" 7 q8_0)
    ("F16" 1 f16) ("BF16" 32 bf16) ("F32" 0 f32) ("COPY" 0 f32))
  "llama-quantize command names, ftype IDs, and base GGML type from b13726.")

(defconst nl-llm-quantize-target-candidate-type-pool
  '(iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs iq4_nl
    q2_k q3_k q4_0 q4_1 q4_k q5_0 q5_1 q5_k q6_k q8_0 f16 bf16)
  "Ordered b13726 tensor candidate pool used by target BPW/size selection.")

(defun nl-llm-quantize-parse-ggml-type (text)
  "Return the GGML type symbol named by TEXT, case-insensitively.
Signal an error for a name absent from the b13726 type table."
  (unless (stringp text) (error "GGML type name must be a string"))
  (let ((name (downcase text)))
    (or (cl-loop for entry in nl-llm-ggml--type-table
                 when (string= name (downcase (symbol-name (car entry))))
                 return (car entry))
        (error "Invalid ggml_type %S" text))))

(defun nl-llm-quantize-parse-target-type (text)
  "Parse a --target-exclude GGML type name or enum ordinal TEXT."
  (unless (stringp text) (error "GGML type must be a string"))
  (or (condition-case nil
          (nl-llm-quantize-parse-ggml-type text)
        (error nil))
      (when (string-match-p "\\`[0-9]+\\'" text)
        (let* ((type (string-to-number text))
               (name (cdr (assq type nl-llm-ggml--enum-names))))
          (when (< type 144) (or name type))))
      (error "Invalid quant type %S" text)))

(defun nl-llm-quantize-parse-target-exclude (text)
  "Parse b13726 `--target-exclude' comma-separated TEXT.
Return the distinct parsed types in their original order.  Numeric values
follow the enum range accepted by b13726, including reserved enum slots."
  (unless (stringp text) (error "Target-exclude value must be a string"))
  (let ((tokens (split-string text "," nil))
        (result nil)
        (seen (make-hash-table :test 'equal)))
    (dolist (token tokens)
      (when (string= token "") (error "Empty quant type in target exclusion"))
      (let ((type (nl-llm-quantize-parse-target-type token)))
        (unless (gethash type seen)
          (puthash type t seen)
          (push type result))))
    (nreverse result)))

(defun nl-llm-quantize-parse-tensor-type (text)
  "Parse TEXT from --tensor-type as (lowercase-regex . GGML-TYPE)."
  (unless (stringp text) (error "Tensor type option must be a string"))
  (let ((separator (string-match "=" text)))
    (unless separator (error "Malformed tensor type %S" text))
    (when (= separator 0) (error "Missing tensor name in %S" text))
    (when (= separator (1- (length text)))
      (error "Missing quantization type in %S" text))
    (cons (downcase (substring text 0 separator))
          (nl-llm-quantize-parse-ggml-type (substring text (1+ separator))))))

(defun nl-llm-quantize-parse-tensor-type-file (file)
  "Read FILE as whitespace-separated --tensor-type assignments."
  (with-temp-buffer
    (insert-file-contents file)
    (let ((tokens (split-string (buffer-string) "[ \t\r\n\f\v]+" t))
          (result nil))
      (dolist (token tokens (nreverse result))
        (push (nl-llm-quantize-parse-tensor-type token) result)))))

(defun nl-llm-quantize-tensor-type-override (tensor-name overrides)
  "Return the first override type matching TENSOR-NAME, or nil.
OVERRIDES is the ordered list returned by the parse functions above."
  (unless (stringp tensor-name) (error "Tensor name must be a string"))
  (let ((name tensor-name) (case-fold-search nil))
    (cl-loop for (pattern . type) in overrides
             when (string-match-p pattern name)
             return type)))

(defun nl-llm-quantize-parse-target-scoring (text)
  "Normalize b13726 --target-scoring TEXT to auto, estimated, or measured."
  (let ((value (downcase text)))
    (if (member value '("auto" "estimated" "measured"))
        value
      (error "Invalid scoring %S for --target-scoring" text))))

(defun nl-llm-quantize-validate-target-options (options)
  "Validate target-selection OPTIONS using b13726 command-line rules.
OPTIONS is a plist with optional :target-bpw, :target-size, and
:target-scoring keys.  Return t when the target flags are consistent."
  (let ((has-bpw (plist-member options :target-bpw))
        (has-size (plist-member options :target-size))
        (scoring (plist-get options :target-scoring)))
    (when (and has-bpw has-size)
      (error "Cannot combine --target-bpw and --target-size"))
    (when (and scoring (not (or has-bpw has-size)))
      (error "--target-scoring needs --target-bpw or --target-size"))
    t))

(defun nl-llm-quantize-prepare-probes (matrix options)
  "Prepare DKL probes from loaded imatrix MATRIX for target OPTIONS.
MATRIX is the plist returned by `nl-llm-quantize-read-imatrix-file'.
OPTIONS may contain :included-weights, :excluded-weights, :target-bpw,
:target-size, and :target-scoring. Return a plist with :scoring, :probes,
:ignored-count, and :reason. Probe tensor inclusion uses the substring
matching performed by b13726 `prepare_imatrix'; probe type names are matched
case-sensitively against `ggml_type_name'."
  (nl-llm-quantize-validate-target-options options)
  (when (and (plist-get options :included-weights)
             (plist-get options :excluded-weights))
    (error "Cannot combine --include-weights and --exclude-weights"))
  (let* ((included (plist-get options :included-weights))
         (excluded (plist-get options :excluded-weights))
         (target (or (and (plist-member options :target-bpw)
                          (/= (plist-get options :target-bpw) -1.0))
                     (and (plist-member options :target-size)
                          (/= (plist-get options :target-size) -1))))
         (scoring (nl-llm-quantize-parse-target-scoring
                   (or (plist-get options :target-scoring) "auto")))
         (matrix-has-values (and (plist-get matrix :entries)
                                 (> (length (plist-get matrix :entries)) 0)))
         (probes (and matrix-has-values (plist-get matrix :probes)))
         (probes (cl-remove-if
                  (lambda (probe)
                    (let ((tensor (plist-get probe :tensor)))
                      (or (and excluded
                               (cl-some (lambda (name) (string-match-p
                                                        (regexp-quote name) tensor))
                                        excluded))
                          (and included
                               (not (cl-some (lambda (name) (string-match-p
                                                            (regexp-quote name) tensor))
                                            included))))))
                  probes))
         (typed
          (cl-loop for probe in probes
                   for type = (cl-loop for (name _block _bytes) in
                                       nl-llm-ggml--type-table
                                       when (string= (symbol-name name)
                                                     (plist-get probe :type))
                                       return name)
                   when type
                   collect (list :tensor (plist-get probe :tensor)
                                 :type type :dkl (plist-get probe :dkl))))
         (unknown (- (length probes) (length typed))))
    (cond
     ((not target)
      (list :scoring "ignored" :probes nil :ignored-count (length probes)
            :reason (and (> (length probes) 0) 'needs-target)))
     ((and (equal scoring "measured") (= (length typed) 0))
      (error "--target-scoring measured needs an imatrix with usable probe rows"))
     ((and (not (equal scoring "estimated")) (> (length typed) 0))
      (list :scoring "measured" :probes typed :ignored-count unknown))
     (t
      (list :scoring "estimated" :probes nil
            :ignored-count (if (equal scoring "estimated")
                               (length typed) unknown)
            :reason (and (equal scoring "estimated")
                         (> (length typed) 0) 'explicit-estimated))))))

(defun nl-llm-quantize-remap-imatrix-tensor-name (name mapped)
  "Map target tensor NAME back to the original imatrix name using MAPPED.
MAPPED is the layer map produced while pruning/remapping tensors: an alist or
hash table from original nonnegative layer numbers to replacement decimal
strings (or the empty string for a removed layer).  This reverses the first
`blk.N.' occurrence as b13726 `remap_imatrix' does.  A nonempty map with no
entry for a block layer signals an error; names without a block layer pass
through unchanged."
  (unless (stringp name) (error "Imatrix tensor name must be a string"))
  (unless (or (null mapped) (hash-table-p mapped) (listp mapped))
    (error "Invalid imatrix layer map"))
  (if (or (null mapped)
          (and (hash-table-p mapped) (= (hash-table-count mapped) 0)))
      name
    (let ((entries nil) (seen (make-hash-table :test 'eql)))
      (if (hash-table-p mapped)
          (maphash (lambda (key value) (push (cons key value) entries)) mapped)
        (setq entries (copy-sequence mapped)))
      (dolist (entry entries)
        (unless (and (consp entry) (integerp (car entry)) (>= (car entry) 0)
                     (stringp (cdr entry)))
          (error "Invalid imatrix layer map entry %S" entry))
        (when (gethash (car entry) seen)
          (error "Duplicate imatrix layer map key %d" (car entry)))
        (puthash (car entry) t seen))
      (setq entries (sort entries (lambda (left right) (< (car left) (car right)))))
      (if (not (string-match "blk\\.\\([0-9]+\\)\\." name)) name
        (let* ((block (match-string 1 name))
               (entry (cl-find block entries :key #'cdr :test #'string=)))
          (unless entry
            (error "Imatrix mapping error for %s" name))
          (concat (substring name 0 (match-beginning 1))
                  (number-to-string (car entry))
                  (substring name (match-end 1))))))))

(defun nl-llm-quantize-target-probe-scales (tensors probes ignored-types)
  "Scale pre-scored TENSORS from b13726 DKL PROBES.
Each tensor has :name, :probe-type, and :candidates; each candidate has
:type and :error.  An optional :probe-name gives the imatrix-side name to
match when layer remapping is active.  PROBES have :tensor, :type, and :dkl.
IGNORED-TYPES is the set of candidate types excluded by the target planner.
Return :scales,
:unprobed tensor names, and measured :scores.  Tensor names must already be
remapped as by b13726 `remap_imatrix'."
  (unless
      (and (listp tensors) (listp probes) (listp ignored-types)
           (cl-every
            (lambda (tensor)
              (and (stringp (plist-get tensor :name))
                   (plist-get tensor :probe-type)
                   (listp (plist-get tensor :candidates))))
            tensors)
           (cl-every
            (lambda (probe)
              (and (stringp (plist-get probe :tensor))
                   (plist-get probe :type)
                   (numberp (plist-get probe :dkl))))
            probes))
    (error "Invalid target probe scale inputs"))
  (let ((rows (make-hash-table :test 'equal))
        (ignored (mapcar (lambda (type)
                           (downcase (plist-get (nl-llm-ggml-type type) :name)))
                         ignored-types))
        (scales nil) (unprobed nil) (scores nil))
    (dolist (probe probes)
      (let* ((name (plist-get probe :tensor))
             (type (downcase (plist-get (nl-llm-ggml-type
                                         (plist-get probe :type)) :name)))
             (key (cons name type)))
        (when (gethash key rows)
          (error "DKL probes repeat %s at %s" name type))
        (puthash key (plist-get probe :dkl) rows)))
    (dolist (tensor tensors)
      (let* ((name (plist-get tensor :name))
             (probe-name (or (plist-get tensor :probe-name) name))
             (type (downcase (plist-get (nl-llm-ggml-type
                                         (plist-get tensor :probe-type)) :name)))
             (key (cons probe-name type))
             (dkl (gethash key rows 'nl-llm-quantize--no-probe)))
        (if (eq dkl 'nl-llm-quantize--no-probe)
            (push name unprobed)
          (if (or (not (numberp dkl)) (not (= dkl dkl))
                  (not (> dkl 0.0)) (> (abs dkl) 1.7976931348623157e+308))
              (push name unprobed)
            (let* ((candidate
                    (cl-find-if
                     (lambda (item)
                       (string= type
                                (downcase (plist-get (nl-llm-ggml-type
                                                      (plist-get item :type)) :name))))
                     (plist-get tensor :candidates)))
                   (err (and candidate (plist-get candidate :error))))
              (unless candidate
                (if (member type ignored)
                    (push name unprobed)
                  (error "%s has no %s candidate to scale" name type)))
              (when candidate
                (unless (and (numberp err) (= err err) (> err 0.0)
                             (<= (abs err) 1.7976931348623157e+308))
                  (error "Invalid target candidate error for %s at %s" name type))
                (let ((scale (/ dkl err)))
                  (push (cons name scale) scales)
                  (push (list :tensor name :type type :dkl dkl
                              :error err :scale scale) scores))))))))
    (when (and probes (null scales))
      (error "No tensor has a measured target score"))
    (list :scales (nreverse scales) :unprobed (nreverse unprobed)
          :scores (nreverse scores))))

(defun nl-llm-quantize--parse-c-number-prefix (text)
  "Return a plist for the C-locale floating prefix in TEXT.
The plist contains :value, :end (the character after the prefix), and :token.
Accept decimal and hexadecimal forms understood by strtod/strtof."
  (unless (stringp text) (error "Numeric option must be a string"))
  (let ((hex-pattern
         "\\`[ \t\r\n\f\v]*\\([+-]?0[xX]\\(?:[0-9A-Fa-f]+\\(?:\\.[0-9A-Fa-f]*\\)?\\|\\.[0-9A-Fa-f]+\\)\\(?:[pP][+-]?[0-9]+\\)?\\)")
        (decimal-pattern
         "\\`[ \t\r\n\f\v]*\\([+-]?\\(?:[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)\\(?:[eE][+-]?[0-9]+\\)?\\)"))
    (unless (or (string-match hex-pattern text)
                (string-match decimal-pattern text))
      (error "Invalid numeric option %S" text))
    (let* ((token (match-string 1 text))
           (end (match-end 1))
           (sign (if (string-prefix-p "-" token) -1.0 1.0))
           (unsigned (if (member (substring token 0 1) '("+" "-"))
                         (substring token 1) token))
           (value
            (if (string-match-p "\\`0[xX]" unsigned)
                (let* ((body (substring unsigned 2))
                       (p (string-match "[pP]" body))
                       (mantissa (if p (substring body 0 p) body))
                       (exponent (if p (string-to-number (substring body (1+ p))) 0))
                       (dot (string-match "\\." mantissa))
                       (whole (if dot (substring mantissa 0 dot) mantissa))
                       (fraction (if dot (substring mantissa (1+ dot)) ""))
                       (number (if (string-empty-p whole) 0.0
                                   (float (string-to-number whole 16))))
                       (place 1.0))
                  (dotimes (i (length fraction))
                    (setq place (/ place 16.0)
                          number (+ number
                                    (* place (string-to-number
                                              (substring fraction i (1+ i)) 16)))))
                  (* sign number (expt 2.0 exponent)))
              (* sign (string-to-number unsigned)))))
      (list :value value :end end :token token))))

(defun nl-llm-quantize--round-f32 (value)
  "Round finite VALUE to IEEE binary32, returning a Lisp number."
  (if (= value 0.0) value
    (let* ((magnitude (abs value))
           (exponent (floor (log magnitude 2.0)))
           (quantum (expt 2.0 (max -149 (- exponent 23))))
           (scaled (/ magnitude quantum))
           (lower (floor scaled))
           (fraction (- scaled lower))
           (rounded (cond ((> fraction 0.5) (1+ lower))
                          ((< fraction 0.5) lower)
                          ((= (% lower 2) 0) lower)
                          (t (1+ lower)))))
      (* (if (< value 0) -1.0 1.0) rounded quantum))))

(defun nl-llm-quantize-parse-target-bpw (text)
  "Parse b13726 `--target-bpw' TEXT and return its binary32 value."
  (let* ((parsed (nl-llm-quantize--parse-c-number-prefix text))
         (raw (plist-get parsed :value))
         (token (plist-get parsed :token))
         (hex (string-match-p "0[xX]" token))
         (power (string-match (if hex "[pP]" "[eE]") token))
         (mantissa (if power (substring token 0 power) token))
         (digits (if hex (substring mantissa (+ (or (string-match "0[xX]" mantissa) 0) 2))
                   mantissa))
         (nonzero (string-match-p (if hex "[1-9a-fA-F]" "[1-9]") digits))
         (value (nl-llm-quantize--round-f32 raw)))
    (unless (and (<= 0.0 value) (<= value 16.0)
                 (or (not nonzero)
                     (>= (abs value) 1.1754943508222875e-38)
                     (and (/= raw 0.0) (= raw value))))
      (error "Invalid target bits per weight %S" text))
    value))

(defun nl-llm-quantize-parse-target-size (text)
  "Parse b13726 `--target-size' TEXT and return the integer byte count."
  (let* ((parsed (nl-llm-quantize--parse-c-number-prefix text))
         (value (plist-get parsed :value))
         (suffix (downcase (substring text (plist-get parsed :end))))
         (multiplier (cond ((member suffix '("" "b")) 1)
                           ((member suffix '("k" "kib")) 1024)
                           ((member suffix '("m" "mib")) (* 1024 1024))
                           ((member suffix '("g" "gib")) (* 1024 1024 1024))
                           ((member suffix '("t" "tib")) (* 1024 1024 1024 1024))
                           (t (error "Invalid target size unit %S" suffix))))
         (bytes (* value multiplier)))
    (unless (and (>= value 0.0) (< bytes 9223372036854775808.0))
      (error "Invalid target file size %S" text))
    (truncate bytes)))

(defun nl-llm-quantize-target-budget
    (options n-elements nq-bytes metadata-bytes candidates pinned-bytes
             pinned-min-bytes)
  "Compute b13726 target byte budget from model size bounds.
OPTIONS contains :target-bpw or :target-size. N-ELEMENTS is the total model
element count; NQ-BYTES is fixed non-quantized data; METADATA-BYTES is GGUF
metadata; CANDIDATES is a list of ascending byte-count lists, one per
variable tensor; PINNED-BYTES and PINNED-MIN-BYTES describe locked tensors.
Return requested/fixed/min/max/clamp/budget fields or signal an error if a
pinned selection makes a below-minimum target unreachable. This ports the
budget decision in b13726 `target_bpw_type'."
  (nl-llm-quantize-validate-target-options options)
  (let* ((has-size (plist-member options :target-size))
         (target (if has-size (plist-get options :target-size)
                   (plist-get options :target-bpw)))
         (variable-min (apply #'+ (mapcar #'car candidates)))
         (variable-max (apply #'+ (mapcar (lambda (row) (car (last row)))
                                          candidates)))
         (fixed (+ nq-bytes pinned-bytes (if has-size metadata-bytes 0)))
         (requested (if has-size target
                      (floor (+ (/ (* target n-elements) 8.0) 0.5))))
         (minimum (+ fixed variable-min))
         (unpinned-minimum (+ (- minimum pinned-bytes) pinned-min-bytes))
         (clamped (< requested minimum)))
    (unless (and (integerp n-elements) (> n-elements 0)
                 (integerp nq-bytes) (>= nq-bytes 0)
                 (integerp metadata-bytes) (>= metadata-bytes 0)
                 (integerp pinned-bytes) (>= pinned-bytes 0)
                 (integerp pinned-min-bytes) (>= pinned-min-bytes 0)
                 (<= pinned-min-bytes pinned-bytes)
                 (numberp target) (>= target 0)
                 (cl-every (lambda (row)
                             (and (listp row) row
                                  (cl-every (lambda (bytes)
                                              (and (integerp bytes) (>= bytes 0))) row)
                                  (equal row (sort (copy-sequence row) #'<))))
                           candidates))
      (error "Invalid target budget inputs"))
    (when (and clamped (>= requested unpinned-minimum))
      (error "Target is unreachable with pinned tensor sizes"))
    (list :requested-bytes requested :fixed-bytes fixed
          :min-total-bytes minimum :max-variable-bytes variable-max
          :unpinned-min-bytes unpinned-minimum :clamped clamped
          :budget-bytes (if clamped variable-min (- requested fixed)))))

(defun nl-llm-quantize-target-relaxation (tensors mu)
  "Choose tensor candidates for Lagrangian multiplier MU.
TENSORS is an ordered list of plists, each with positive :boost and a
:candidates list of (:bytes N :error FLOAT) plists. Return :choices (candidate
indices), :bytes, and :cost. The comparison ports the b13726 relaxation in
`target_bpw_type', including its epsilon and smaller-byte tie break."
  (unless (and (numberp mu) (>= mu 0)
               (cl-every
                (lambda (tensor)
                  (let ((boost (plist-get tensor :boost))
                        (candidates (plist-get tensor :candidates)))
                    (and (numberp boost) (> boost 0)
                         (listp candidates) candidates
                         (cl-every
                          (lambda (candidate)
                            (and (integerp (plist-get candidate :bytes))
                                 (>= (plist-get candidate :bytes) 0)
                                 (numberp (plist-get candidate :error))))
                          candidates))))
                tensors))
    (error "Invalid target relaxation inputs"))
  (let ((choices nil) (bytes 0) (cost 0.0))
    (dolist (tensor tensors)
      (let* ((candidates (plist-get tensor :candidates))
             (boost (plist-get tensor :boost))
             (effective-mu (/ mu boost))
             (best 0)
             (best-candidate (car candidates)))
        (cl-loop for candidate in (cdr candidates)
                 for index from 1
                 for lr = (+ (- (plist-get candidate :error)
                                (plist-get best-candidate :error))
                             (* effective-mu
                                (- (float (plist-get candidate :bytes))
                                   (plist-get best-candidate :bytes))
                                8.0))
                 when (or (< lr -1.0e-12)
                          (and (<= (abs lr) 1.0e-12)
                               (< (plist-get candidate :bytes)
                                  (plist-get best-candidate :bytes))))
                 do (setq best index best-candidate candidate))
        (push best choices)
        (setq bytes (+ bytes (plist-get best-candidate :bytes))
              cost (+ cost (plist-get best-candidate :error)))))
    (list :choices (nreverse choices) :bytes bytes :cost cost)))

(defun nl-llm-quantize-target-auction (tensors budget)
  "Select candidate indices under byte BUDGET with b13726's target auction.
TENSORS uses the same candidate plist format as
`nl-llm-quantize-target-relaxation'. Return :choices, :bytes, and weighted
:cost. This ports the multiplier search and greedy up/down budget allocation
in `target_bpw_type'; outer tensor scoring and boosts must be supplied by the
caller."
  (unless (and (integerp budget) (>= budget 0)
               (cl-every
                (lambda (tensor)
                  (let ((boost (plist-get tensor :boost))
                        (candidates (plist-get tensor :candidates)))
                    (and (numberp boost) (> boost 0)
                         (listp candidates) candidates
                         (cl-every
                          (lambda (candidate)
                            (and (integerp (plist-get candidate :bytes))
                                 (>= (plist-get candidate :bytes) 0)
                                 (numberp (plist-get candidate :error))))
                          candidates)
                         (cl-loop for (a b) on candidates while b
                                  always (< (plist-get a :bytes)
                                            (plist-get b :bytes))))))
                tensors))
    (error "Invalid target auction inputs"))
  (let* ((n (length tensors))
         (mins (mapcar (lambda (tensor)
                         (plist-get (car (plist-get tensor :candidates)) :bytes))
                       tensors))
         (maxs (mapcar (lambda (tensor)
                         (plist-get (car (last (plist-get tensor :candidates))) :bytes))
                       tensors))
         (minimum (apply #'+ mins))
         (maximum (apply #'+ maxs))
         (choices (make-vector n 0)))
    (cond
     ((<= budget minimum) nil)
     ((>= budget maximum)
      (dotimes (i n)
        (aset choices i (1- (length (plist-get (nth i tensors) :candidates))))))
     (t
      (let* ((lo 0.0) (hi 1.0) (hi-choices nil) (over nil) (under nil)
             (hi-bytes 0) (mid-bytes 0) (gap-over 1.0e+300) (gap-under 1.0e+300))
        (setq hi-bytes (plist-get (nl-llm-quantize-target-relaxation tensors lo) :bytes))
        (let ((safety 0))
          (while (< safety 60)
            (let ((result (nl-llm-quantize-target-relaxation tensors hi)))
              (setq hi-choices (plist-get result :choices)
                    hi-bytes (plist-get result :bytes)))
            (if (<= hi-bytes budget)
                (setq safety 60)
              (setq hi (* hi 2.0) safety (1+ safety)))))
        (dotimes (_ 40)
          (let* ((mu (* 0.5 (+ lo hi)))
                 (result (nl-llm-quantize-target-relaxation tensors mu))
                 (selected (plist-get result :choices)))
            (setq mid-bytes (plist-get result :bytes))
            (let ((gap (abs (- mid-bytes budget))))
              (if (> mid-bytes budget)
                  (progn
                    (setq lo mu)
                    (when (< gap gap-over)
                      (setq gap-over gap over selected)))
                (setq hi mu)
                (when (< gap gap-under)
                  (setq gap-under gap under selected))))))
        (setq choices (vconcat (or under over
                                  (and (<= hi-bytes budget) hi-choices)
                                  (make-list n 0))))
        (cl-labels
            ((tensor (i) (nth i tensors))
             (candidate (i j) (nth j (plist-get (tensor i) :candidates)))
             (current-bytes ()
               (let ((sum 0) (i 0))
                 (while (< i n)
                   (setq sum (+ sum (plist-get (candidate i (aref choices i)) :bytes))
                         i (1+ i)))
                 sum))
             (push-upgrade (heap i)
               (let* ((next (1+ (aref choices i)))
                      (list (plist-get (tensor i) :candidates)))
                 (when (< next (length list))
                   (let* ((cur (candidate i (aref choices i)))
                          (nxt (candidate i next))
                          (err (max 0.0 (- (plist-get cur :error)
                                           (plist-get nxt :error))))
                          (delta (- (plist-get nxt :bytes) (plist-get cur :bytes)))
                          (score (/ (* err (plist-get (tensor i) :boost))
                                    (float delta)))
                          (node (list i next score))
                          (size (length heap))
                          (hole size)
                          (done nil))
                     (setq heap (vconcat heap (vector nil)))
                     (while (and (> hole 0) (not done))
                       (let* ((parent (/ (1- hole) 2))
                              (parent-node (aref heap parent)))
                         (if (< (nth 2 parent-node) score)
                             (progn (aset heap hole parent-node) (setq hole parent))
                           (setq done t))))
                     (aset heap hole node))))
                     heap)
             (pop-upgrade (heap)
               (let* ((top (aref heap 0))
                      (len (1- (length heap)))
                      (value (aref heap len)))
                 (setq heap (cl-subseq heap 0 len))
                 (when (> len 0)
                   (let ((hole 0) (second 2) (done nil))
                     (while (< second len)
                       (when (< (nth 2 (aref heap second))
                                (nth 2 (aref heap (1- second))))
                         (setq second (1- second)))
                       (aset heap hole (aref heap second))
                       (setq hole second second (+ (* 2 hole) 2)))
                     (when (= second len)
                       (aset heap hole (aref heap (1- second)))
                       (setq hole (1- second)))
                     (let ((final hole))
                       (while (and (> final 0) (not done))
                         (let* ((parent (/ (1- final) 2))
                                (parent-node (aref heap parent)))
                           (if (< (nth 2 parent-node) (nth 2 value))
                               (progn (aset heap final parent-node) (setq final parent))
                             (setq done t))))
                       (aset heap final value))))
                 (list top heap)))
             (allocate ()
               (let ((heap []))
                 (dotimes (i n) (setq heap (push-upgrade heap i)))
                 (let ((cb (current-bytes)))
                   (while (> (length heap) 0)
                     (let* ((popped (pop-upgrade heap))
                            (node (car popped))
                            (i (nth 0 node))
                            (next (nth 1 node)))
                       (setq heap (cadr popped))
                       (when (< (aref choices i) next)
                         (let ((delta (- (plist-get (candidate i next) :bytes)
                                         (plist-get (candidate i (aref choices i)) :bytes))))
                           (when (<= (+ cb delta) budget)
                             (setq cb (+ cb delta))
                             (aset choices i next)
                             (setq heap (push-upgrade heap i)))))))))))
        (allocate)
        (let ((under (copy-sequence choices))
              (under-cost 0.0)
              (over-choices (or over (plist-get
                                    (nl-llm-quantize-target-relaxation tensors 0.0)
                                    :choices)))
              (cb 0))
          (dotimes (i n)
            (setq under-cost
                  (+ under-cost
                     (* (plist-get (tensor i) :boost)
                        (plist-get (candidate i (aref choices i)) :error))))
          (setq choices (vconcat over-choices))
          (setq cb (current-bytes))
          (while (> cb budget)
            (let ((best -1) (best-score 1.0e+300))
              (dotimes (i n)
                (let ((choice (aref choices i)))
                  (when (> choice 0)
                    (let* ((tn (tensor i))
                           (prev (candidate i (1- choice)))
                           (cur (candidate i choice))
                           (error (* (plist-get tn :boost)
                                     (max 0.0 (- (plist-get prev :error)
                                                 (plist-get cur :error)))))
                           (freed (- (plist-get cur :bytes) (plist-get prev :bytes)))
                           (score (/ error (float (min freed (- cb budget))))))
                      (when (< score best-score)
                        (setq best i best-score score))))))
              (if (< best 0)
                  (setq cb budget)
                (setq cb (- cb (- (plist-get (candidate best (aref choices best)) :bytes)
                                  (plist-get (candidate best (1- (aref choices best))) :bytes))))
                (aset choices best (1- (aref choices best))))))
          (allocate)
          (let ((cost 0.0))
            (dotimes (i n)
              (setq cost
                    (+ cost (* (plist-get (tensor i) :boost)
                               (plist-get (candidate i (aref choices i)) :error)))))
            (when (or (> (current-bytes) budget)
                      (>= cost (* under-cost 0.92)))
              (setq choices under)))))))))
    (let ((bytes 0) (cost 0.0) (indices (append choices nil)))
      (dotimes (i n)
        (let* ((candidate (nth (aref choices i)
                               (plist-get (nth i tensors) :candidates))))
          (setq bytes (+ bytes (plist-get candidate :bytes))
                cost (+ cost (* (plist-get (nth i tensors) :boost)
                                (plist-get candidate :error))))))
      (list :choices indices :bytes bytes :cost cost))))

(defun nl-llm-quantize-target-dense-ffn-down-outliers (tensors global-bpw)
  "Return b13726 dense FFN-down outlier indices from TENSORS.
Each tensor plist supplies :name and its chosen :bpw. The target planner
checks this role only at global BPW 2.2 or greater, requires eight matching
layers, and marks choices more than 2 BPW below the role median."
  (unless (and (numberp global-bpw)
               (cl-every (lambda (tensor)
                           (and (stringp (plist-get tensor :name))
                                (numberp (plist-get tensor :bpw))))
                         tensors))
    (error "Invalid dense FFN-down inputs"))
  (when (>= global-bpw 2.2)
    (let ((role nil))
      (cl-loop for tensor in tensors for index from 0
               when (string-match-p
                     "\\`blk\\.[0-9]+\\.ffn_down\\.weight\\'"
                     (plist-get tensor :name))
               do (push (cons index (plist-get tensor :bpw)) role))
      (when (>= (length role) 8)
        (let* ((ordered (sort (mapcar #'cdr role) #'<))
               (count (length ordered))
               (middle (/ count 2))
               (median (if (= (% count 2) 0)
                           (* 0.5 (+ (nth (1- middle) ordered)
                                     (nth middle ordered)))
                         (nth middle ordered))))
          (cl-loop for pair in (nreverse role)
                   when (> (- median (cdr pair)) 2.0)
                   collect (car pair)))))))

(defun nl-llm-quantize-target-expert-down-cap (tensors budget)
  "Apply b13726's expert FFN-down sibling cap, then rerun the auction.
TENSORS are ordered plists with :name, positive :n-elements, :boost, :choice,
and :candidates. Candidate plists have :type, :bpw, :bytes, and :error.
Return original candidate indices in :choices, plus :outliers and :pinned.
This ports the low-target-BPW expert down-projection cap after the first
auction; callers provide its selected candidates and byte budget."
  (unless (and (integerp budget) (>= budget 0)
               (cl-every
                (lambda (tensor)
                  (let ((candidates (plist-get tensor :candidates))
                        (choice (plist-get tensor :choice)))
                    (and (stringp (plist-get tensor :name))
                         (integerp (plist-get tensor :n-elements))
                         (> (plist-get tensor :n-elements) 0)
                         (numberp (plist-get tensor :boost))
                         (> (plist-get tensor :boost) 0)
                         (integerp choice) (>= choice 0)
                         (listp candidates) candidates (< choice (length candidates))
                         (cl-every (lambda (candidate)
                                     (and (numberp (plist-get candidate :bpw))
                                          (integerp (plist-get candidate :bytes))
                                          (>= (plist-get candidate :bytes) 0)
                                          (numberp (plist-get candidate :error))))
                                   candidates))))
                tensors))
    (error "Invalid expert FFN-down inputs"))
  (let* ((count (length tensors))
         (choices (vconcat (mapcar (lambda (tensor) (plist-get tensor :choice)) tensors)))
         (role nil) (siblings nil))
    (cl-loop for tensor in tensors for i from 0
             for name = (plist-get tensor :name)
             do (cond
                 ((string-match-p "\\`blk\\.[0-9]+\\.ffn_down_exps\\.weight\\'" name)
                  (push i role))
                 ((or (string-match-p "\\`blk\\.[0-9]+\\.ffn_gate_exps\\.weight\\'" name)
                      (string-match-p "\\`blk\\.[0-9]+\\.ffn_up_exps\\.weight\\'" name))
                  (push i siblings))))
    (setq role (nreverse role) siblings (nreverse siblings))
    (cl-labels
        ((candidate-bpw (candidate)
           (nl-llm-quantize--round-f32 (plist-get candidate :bpw)))
         (current-bpw (i)
           (candidate-bpw
            (nth (aref choices i) (plist-get (nth i tensors) :candidates))))
         (auction-candidates (candidates)
           (mapcar (lambda (candidate)
                     (let ((copy (copy-sequence candidate)))
                       (plist-put copy :bpw (candidate-bpw candidate))
                       (plist-put copy :error
                                  (nl-llm-quantize--round-f32
                                   (plist-get candidate :error)))
                       copy))
                   candidates))
         (mean-bpw (indices)
           (let ((numerator 0.0) (denominator 0))
             (dolist (i indices)
               (let ((elements (plist-get (nth i tensors) :n-elements)))
                 (setq numerator (+ numerator (* (float elements) (current-bpw i))
                                   )
                       denominator (+ denominator elements))))
             (if (> denominator 0) (/ numerator (float denominator)) -1.0))))
      (let* ((down-bpw (mean-bpw role))
             (gate (mean-bpw (cl-loop for i in siblings
                                      when (string-match-p "ffn_gate_exps"
                                                           (plist-get (nth i tensors) :name))
                                      collect i)))
             (up (mean-bpw (cl-loop for i in siblings
                                    when (string-match-p "ffn_up_exps"
                                                         (plist-get (nth i tensors) :name))
                                    collect i)))
             (sibling-bpw (max gate up))
             (outliers (cl-loop for i in role
                                when (> (current-bpw i) sibling-bpw) collect i)))
        (if (or (null role) (<= sibling-bpw 0.0) (<= down-bpw sibling-bpw)
                (null outliers))
            (list :choices (append choices nil) :outliers nil :pinned nil)
          (let ((locked-bytes 0) (pinned nil) (remaining nil) (maps nil))
            (dotimes (i count)
              (let* ((tensor (nth i tensors))
                     (candidates (plist-get tensor :candidates))
                     (choice (aref choices i)))
                (cond
                 ((member i outliers)
                  (let ((best -1) (best-bpw -1.0))
                    (cl-loop for candidate in candidates for j from 0
                             for bpw = (candidate-bpw candidate)
                             when (and (<= bpw sibling-bpw) (> bpw best-bpw))
                             do (setq best j best-bpw bpw))
                    (if (< best 0)
                        (progn (push (cons i tensor) remaining)
                               (push (cons i (number-sequence 0 (1- (length candidates)))) maps))
                      (setq choice best)
                      (setq locked-bytes (+ locked-bytes
                                            (plist-get (nth choice candidates) :bytes)))
                      (push (cons i choice) pinned))))
                 ((member i siblings)
                  (setq locked-bytes (+ locked-bytes
                                        (plist-get (nth choice candidates) :bytes)))
                  (push (cons i choice) pinned))
                 (t
                  (when (member i role)
                    (let* ((kept nil) (mapping nil))
                      (cl-loop for candidate in candidates for j from 0
                               when (<= (candidate-bpw candidate) sibling-bpw)
                               do (push candidate kept) (push j mapping))
                      (setq kept (nreverse kept) mapping (nreverse mapping))
                      (let ((new-choice (cl-position (plist-get (nth choice candidates) :type)
                                                     kept :key (lambda (candidate)
                                                                (plist-get candidate :type))
                                                     :test #'equal)))
                        (when new-choice
                          (setq candidates kept choice new-choice
                                tensor (copy-sequence tensor))
                          (plist-put tensor :candidates candidates)
                          (push (cons i mapping) maps)))))
                  (push (cons i tensor) remaining)
                  (unless (assq i maps)
                    (push (cons i (number-sequence 0 (1- (length candidates)))) maps))))))
            (setq remaining (nreverse remaining) maps (nreverse maps) pinned (nreverse pinned))
            (let ((auction-tensors nil) (remaining-indices nil))
              (dolist (item remaining)
                (let ((original (car item)) (tensor (cdr item)))
                  (push original remaining-indices)
                  (push (list :boost (nl-llm-quantize--round-f32
                                      (plist-get tensor :boost))
                              :candidates (auction-candidates
                                           (plist-get tensor :candidates)))
                        auction-tensors)))
              (setq remaining-indices (nreverse remaining-indices)
                    auction-tensors (nreverse auction-tensors))
              (let* ((selected (nl-llm-quantize-target-auction
                                auction-tensors (max 0 (- budget locked-bytes))))
                     (result (copy-sequence choices)))
                (dolist (entry pinned) (aset result (car entry) (cdr entry)))
                (cl-loop for i in remaining-indices
                         for position from 0
                         for selected-index = (nth position (plist-get selected :choices))
                         for mapping = (cdr (assq i maps))
                         do (aset result i (or (nth selected-index mapping) selected-index)))
                (list :choices (append result nil) :outliers outliers
                      :pinned (mapcar #'car pinned))))))))))

(defun nl-llm-quantize-simplify-pareto-candidates (candidates)
  "Return b13726's Pareto/convex-hull simplification of CANDIDATES.
Each candidate plist has integer :bytes, binary64 :error, and integer :type.
The result sorts by bytes/error/type, keeps the least-error item at each byte
count, drops non-improving errors, then removes non-convex interior points."
  (unless (cl-every
           (lambda (candidate)
             (and (integerp (plist-get candidate :bytes))
                  (>= (plist-get candidate :bytes) 0)
                  (numberp (plist-get candidate :error))
                  (integerp (plist-get candidate :type))))
           candidates)
    (error "Invalid Pareto candidate list"))
  (let ((sorted
         (sort (copy-sequence candidates)
               (lambda (a b)
                 (let ((ab (plist-get a :bytes)) (bb (plist-get b :bytes))
                       (ae (plist-get a :error)) (be (plist-get b :error))
                       (at (plist-get a :type)) (bt (plist-get b :type)))
                   (or (< ab bb)
                       (and (= ab bb)
                            (or (< ae be) (and (= ae be) (< at bt))))))))))
    (let ((unique nil) (last-bytes nil))
      (dolist (candidate sorted)
        (unless (equal (plist-get candidate :bytes) last-bytes)
          (push candidate unique)
          (setq last-bytes (plist-get candidate :bytes))))
      (setq unique (nreverse unique))
      (let ((best-error 1.0e+300) (improving nil))
        (dolist (candidate unique)
          (let ((error (plist-get candidate :error)))
            (when (< error best-error)
              (setq best-error error)
              (push candidate improving))))
        (setq improving (nreverse improving))
        (if (< (length improving) 3)
            improving
          (let ((hull nil))
            (dolist (candidate improving)
              (let ((finished nil))
                (while (and (>= (length hull) 2) (not finished))
                (let* ((a (nth (- (length hull) 2) hull))
                       (b (car (last hull)))
                       (cross (- (* (- (float (plist-get b :bytes))
                                             (float (plist-get a :bytes)))
                                        (- (plist-get candidate :error)
                                           (plist-get a :error)))
                                 (* (- (float (plist-get candidate :bytes))
                                       (float (plist-get a :bytes)))
                                    (- (plist-get b :error)
                                       (plist-get a :error))))))
                  (if (<= cross 1.0e-12)
                      (setq hull (butlast hull))
                    (setq finished t)))))
              (setq hull (append hull (list candidate))))
            hull))))))

(defconst nl-llm-quantize--target-type-pool
  '("iq1_s" "iq1_m" "iq2_xxs" "iq2_xs" "iq2_s" "iq3_xxs" "iq3_s"
    "iq4_xs" "iq4_nl" "q2_k" "q3_k" "q4_0" "q4_1" "q4_k"
    "q5_0" "q5_1" "q5_k" "q6_k" "q8_0" "f16" "bf16")
  "b13726 `target_bpw_type' type pool in source order.")

(defun nl-llm-quantize-target-dense-ffn-fill-type (median-bpw ignored-types)
  "Choose the b13726 dense FFN-down cap type for MEDIAN-BPW.
IGNORED-TYPES is a list of GGML type names, symbols, or IDs. Return a plist
with :type (lowercase GGML type name) and :bpw, or nil when the fallback
Q8_0 is ignored and no pool type reaches the median."
  (unless (and (numberp median-bpw) (listp ignored-types))
    (error "Invalid dense FFN fill type inputs"))
  (let* ((ignored (mapcar (lambda (type)
                            (downcase (plist-get (nl-llm-ggml-type type) :name)))
                          ignored-types))
         (is-iq '("iq1_s" "iq1_m" "iq2_xxs" "iq2_xs" "iq2_s"
                  "iq3_xxs" "iq3_s" "iq4_nl" "iq4_xs"))
         (best-type "q8_0") (best-bpw 1.0e+300) (best-rank 3))
    (dolist (name nl-llm-quantize--target-type-pool)
      (unless (or (member name '("f16" "bf16")) (member name ignored))
        (let* ((descriptor (nl-llm-ggml-type name))
               (bpw (/ (* 8.0 (plist-get descriptor :bytes))
                       (float (plist-get descriptor :block))))
               (rank (cond ((member name '("q2_k" "q3_k" "q4_k" "q5_k" "q6_k")) 0)
                           ((member name is-iq) 1)
                           (t 2))))
          (when (and (>= bpw median-bpw)
                     (or (< bpw best-bpw)
                         (and (= bpw best-bpw) (< rank best-rank))))
            (setq best-type name best-bpw bpw best-rank rank)))))
    (if (= best-bpw 1.0e+300)
        (unless (member "q8_0" ignored)
          (list :type "q8_0" :bpw
                (/ (* 8.0 (plist-get (nl-llm-ggml-type "q8_0") :bytes))
                   (float (plist-get (nl-llm-ggml-type "q8_0") :block)))))
      (list :type best-type :bpw best-bpw))))

(defun nl-llm-quantize-target-type-pool-available (ignored-types)
  "Return b13726 target-pool type names left after IGNORED-TYPES.
Signal an error when the ignore list excludes every entry in the planner's
selection pool, matching the early `target_bpw_type' guard."
  (unless (listp ignored-types) (error "Invalid target exclusion list"))
  (let ((ignored (mapcar (lambda (type)
                           (downcase (plist-get (nl-llm-ggml-type type) :name)))
                         ignored-types)))
    (let ((available (cl-remove-if (lambda (name) (member name ignored))
                                   nl-llm-quantize--target-type-pool)))
      (unless available
        (error "--target-exclude excludes every type in target selection pool"))
      available)))

(defun nl-llm-quantize-plan-target-candidates
    (options n-elements nonquant-bytes metadata-bytes tensors
             pinned-bytes pinned-min-bytes)
  "Select pre-scored TENSORS for b13726 target-size/BPW OPTIONS.
Each tensor supplies :boost and a :candidates list with :type, :bytes, and
binary64 :error. Fixed and pinned byte accounting follows
`nl-llm-quantize-target-budget'; each variable candidate list is Pareto
pruned before the multiplier auction. Return budget details, selected
candidate plists, total bytes, and weighted error. Candidate scoring and GGUF
model traversal remain caller responsibilities."
  (unless (and (listp tensors)
               (cl-every
                (lambda (tensor)
                  (and (numberp (plist-get tensor :boost))
                       (> (plist-get tensor :boost) 0)
                       (listp (plist-get tensor :candidates))
                       (plist-get tensor :candidates)
                       (cl-every (lambda (candidate)
                                   (and (integerp (plist-get candidate :bytes))
                                        (>= (plist-get candidate :bytes) 0)
                                        (numberp (plist-get candidate :error))
                                        (integerp (plist-get candidate :type))))
                                 (plist-get tensor :candidates))))
                tensors))
    (error "Invalid pre-scored target tensors"))
  (let* ((pruned
          (mapcar (lambda (tensor)
                    (cons tensor
                          (nl-llm-quantize-simplify-pareto-candidates
                           (plist-get tensor :candidates))))
                  tensors))
         (byte-rows (mapcar (lambda (entry)
                              (mapcar (lambda (candidate)
                                        (plist-get candidate :bytes))
                                      (cdr entry)))
                            pruned))
         (budget-info (nl-llm-quantize-target-budget
                       options n-elements nonquant-bytes metadata-bytes byte-rows
                       pinned-bytes pinned-min-bytes))
         (auction-tensors
          (mapcar (lambda (entry)
                    (list :boost (nl-llm-quantize--round-f32
                                  (plist-get (car entry) :boost))
                          :candidates
                          (mapcar (lambda (candidate)
                                    (list :bytes (plist-get candidate :bytes)
                                          :error (plist-get candidate :error)))
                                  (cdr entry))))
                  pruned))
         (selected (nl-llm-quantize-target-auction
                    auction-tensors (plist-get budget-info :budget-bytes)))
         (selected-candidates nil)
         (total-error (plist-get selected :cost)))
    (cl-loop for entry in pruned
             for index in (plist-get selected :choices)
             for candidate = (nth index (cdr entry))
             do (let ((name (plist-get (car entry) :name))
                      (copy (copy-sequence candidate)))
                  (when name (setq copy (plist-put copy :name name)))
                  (push copy selected-candidates)))
    (setq selected-candidates (nreverse selected-candidates))
    (list :budget budget-info
          :choices (plist-get selected :choices)
          :candidates selected-candidates
          :variable-bytes (plist-get selected :bytes)
          :total-bytes (+ (plist-get budget-info :fixed-bytes)
                          (plist-get selected :bytes))
          :cost total-error)))

(defun nl-llm-quantize-target-apply-selections (resolved selections)
  "Apply named target-plan SELECTIONS to RESOLVED tensor records.
Each selection is a plist with :name and a GGML :type (name, symbol, or ID).
Signal an error for duplicate or unknown names and return copied records in
their original order.  This connects planner choices to the file converter."
  (unless (and (listp resolved) (listp selections)
               (cl-every (lambda (entry)
                           (and (stringp (plist-get entry :name))
                                (plist-get entry :type))) resolved))
    (error "Invalid target plan selection arguments"))
  (let ((records (make-hash-table :test 'equal))
        (selected (make-hash-table :test 'equal)))
    (dolist (record resolved)
      (let ((name (plist-get record :name)))
        (when (gethash name records)
          (error "Duplicate resolved tensor name %s" name))
        (puthash name record records)))
    (dolist (selection selections)
      (unless (and (stringp (plist-get selection :name))
                   (plist-get selection :type))
        (error "Malformed target plan selection %S" selection))
      (let* ((name (plist-get selection :name))
             (descriptor (nl-llm-ggml-type (plist-get selection :type)))
             (type (intern (downcase (plist-get descriptor :name)))))
        (unless (gethash name records)
          (error "Target plan selected unknown tensor %s" name))
        (when (gethash name selected)
          (error "Target plan selected tensor %s more than once" name))
        (unless (memq type nl-llm-quantize--quantized-types)
          (error "Target plan selected non-quantized type %s" type))
        (puthash name type selected)))
    (mapcar (lambda (record)
              (let ((type (gethash (plist-get record :name) selected)))
                (if type
                    (let ((copy (copy-sequence record)))
                      (plist-put copy :type type))
                  record)))
            resolved)))

(defun nl-llm-quantize-target-apply-boosts (tensors budget tied-embeddings
                                                   &optional probed-names)
  "Apply b13726 target-priority boosts to pre-scored TENSORS.
TENSORS have :name, :n-elements, optional :boost, and candidates with
binary32 :bpw and binary64 :error. BUDGET is the variable-tensor byte budget.
TIED-EMBEDDINGS enables the special token embedding boost. PROBED-NAMES is a
list of tensors whose measured probe scores must bypass automatic boosts.
Return :global-bpw and copied :tensors, preserving the caller's entries."
  (unless (and (integerp budget) (>= budget 0)
               (memq tied-embeddings '(nil t))
               (or (null probed-names)
                   (cl-every #'stringp probed-names))
               (cl-every
                (lambda (tensor)
                  (and (stringp (plist-get tensor :name))
                       (integerp (plist-get tensor :n-elements))
                       (> (plist-get tensor :n-elements) 0)
                       (or (null (plist-get tensor :boost))
                           (numberp (plist-get tensor :boost)))
                       (cl-every (lambda (candidate)
                                   (and (numberp (plist-get candidate :bpw))
                                        (numberp (plist-get candidate :error))))
                                 (plist-get tensor :candidates))))
                tensors))
    (error "Invalid target boost inputs"))
  (let* ((total-elements (apply #'+ (mapcar (lambda (tensor)
                                               (plist-get tensor :n-elements))
                                             tensors)))
         (global-bpw (if (> total-elements 0)
                         (/ (* 8.0 budget) (float total-elements))
                       0.0))
         (result nil))
    (dolist (tensor tensors)
      (let* ((name (plist-get tensor :name))
             (elements (plist-get tensor :n-elements))
             (boost (or (plist-get tensor :boost) 1.0))
             (copy (copy-sequence tensor))
             (candidates (plist-get tensor :candidates)))
        (unless (member name probed-names)
          (cond
           ((string-match-p "ffn_down.weight" name)
            (if (< global-bpw 2.2)
                (setq candidates
                      (mapcar (lambda (candidate)
                                (let ((item (copy-sequence candidate))
                                      (bpw (nl-llm-quantize--round-f32
                                            (plist-get candidate :bpw))))
                                  (plist-put item :error
                                             (* (plist-get candidate :error)
                                                (+ 1.0 (expt 2.0 (- 3.0 bpw)))) )
                                  item))
                              candidates))
              (setq boost 6.0)))
           ((string= name "output.weight") (setq boost 3.0))
           ((string-match-p "attn_v" name) (setq boost 1.25))
           ((and tied-embeddings (string= name "token_embd.weight")
                 (>= global-bpw 2.2))
            (let ((share (/ (float elements) (float total-elements))))
              (setq boost (if (<= share 0.10) 2.5
                            (max 1.25 (* 2.5 (- 1.0 (* 3.0 (- share 0.10)))))))))))
        (plist-put copy :boost (nl-llm-quantize--round-f32 boost))
        (when (not (eq candidates (plist-get tensor :candidates)))
          (plist-put copy :candidates candidates))
        (push copy result)))
    (list :global-bpw global-bpw :tensors (nreverse result))))

(defun nl-llm-quantize--target-score-swap (values left right)
  "Swap VALUES at LEFT and RIGHT."
  (let ((value (aref values left)))
    (aset values left (aref values right))
    (aset values right value)))

(defun nl-llm-quantize--target-score-partition (values first last)
  "Partition VALUES between FIRST and LAST with libstdc++'s median pivot."
  (let* ((middle (+ first (/ (- last first) 2)))
         (a (1+ first)) (b middle) (c (1- last)))
    (cond
     ((< (aref values a) (aref values b))
      (cond ((< (aref values b) (aref values c))
             (nl-llm-quantize--target-score-swap values first b))
            ((< (aref values a) (aref values c))
             (nl-llm-quantize--target-score-swap values first c))
            (t (nl-llm-quantize--target-score-swap values first a))))
     ((< (aref values a) (aref values c))
      (nl-llm-quantize--target-score-swap values first a))
     ((< (aref values b) (aref values c))
      (nl-llm-quantize--target-score-swap values first c))
     (t (nl-llm-quantize--target-score-swap values first b)))
    (let ((left (1+ first)) (right last) (pivot first))
      (catch 'partition-done
        (while t
          (while (< (aref values left) (aref values pivot))
            (setq left (1+ left)))
          (setq right (1- right))
          (while (< (aref values pivot) (aref values right))
            (setq right (1- right)))
          (if (< left right)
              (progn
                (nl-llm-quantize--target-score-swap values left right)
                (setq left (1+ left)))
            (throw 'partition-done left)))))))

(defun nl-llm-quantize--target-score-introselect (values nth first last)
  "Place VALUES[NTH] as libstdc++ `nth_element' does in [FIRST,LAST)."
  (let ((depth (* 2 (floor (log (- last first) 2.0)))))
    (while (> (- last first) 3)
      (when (= depth 0)
        ;; The heap-selection fallback is only reached on severely unbalanced
        ;; partitions; retain a deterministic correct selection in that case.
        (let ((ordered (sort (cl-subseq (append values nil) first last) #'<)))
          (cl-loop for value in ordered for index from first do
                   (aset values index value)))
        (setq first last))
      (unless (= first last)
        (setq depth (1- depth))
        (let ((cut (nl-llm-quantize--target-score-partition values first last)))
          (if (<= cut nth)
              (setq first cut)
            (setq last cut)))))
    (when (< first last)
      (let ((index (1+ first)))
        (while (< index last)
          (if (< (aref values index) (aref values first))
              (let ((value (aref values index)) (move index))
                (while (> move first)
                  (aset values move (aref values (1- move)))
                  (setq move (1- move)))
                (aset values first value))
            (let ((value (aref values index)) (move index))
              (while (and (> move first)
                          (< value (aref values (1- move))))
                (aset values move (aref values (1- move)))
                (setq move (1- move)))
              (aset values move value)))
          (setq index (1+ index))))))
  values)

(defun nl-llm-quantize-target-score-mse-rows (slices)
  "Score quantized rows using b13726's unweighted normalized MSE.
SLICES is a list of plists with positive :n-rows and :rows. Each row is a
plist with binary32 :source and :dequantized vectors of equal length. Return
the weighted sum in :error and :mse. This ports the unweighted branch of
`compute_quant_error' for unweighted, values-only, and values-plus-activation
paths. WCE and trimming paths are handled separately."
  (unless (and (listp slices)
               (cl-every
                (lambda (slice)
                  (and (integerp (plist-get slice :n-rows))
                       (> (plist-get slice :n-rows) 0)
                       (listp (plist-get slice :rows))
                       (let ((values (plist-get slice :values))
                             (activations (plist-get slice :activations)))
                         (and (or (null values)
                                  (and (vectorp values)
                                       (cl-every #'numberp values)))
                              (or (null activations)
                                  (and (vectorp activations)
                                       (cl-every #'numberp activations)))))
                       (cl-every
                        (lambda (row)
                          (let ((source (plist-get row :source))
                                (decoded (plist-get row :dequantized)))
                            (and (vectorp source) (vectorp decoded)
                                 (> (length source) 0)
                                 (= (length source) (length decoded))
                                 (cl-every #'numberp source)
                                 (cl-every #'numberp decoded))))
                        (plist-get slice :rows))))
                slices))
    (error "Invalid target MSE rows"))
  (let ((total 0.0))
    (dolist (slice slices)
      (let ((row-scores nil) (count 0)
            (values (plist-get slice :values))
            (activations (plist-get slice :activations)))
        (dolist (row (plist-get slice :rows))
          (let ((source (plist-get row :source))
                (decoded (plist-get row :dequantized))
                (norm 0.0) (error-sum 0.0)
                (bias-sum 0.0) (bias-error 0.0))
            (when (and values (/= (length values) (length source)))
              (error "Target MSE weight length mismatch"))
            (when (and activations (/= (length activations) (length source)))
              (error "Target MSE activation length mismatch"))
            (dotimes (index (length source))
              (let* ((x (nl-llm-quantize--round-f32 (aref source index)))
                     (y (nl-llm-quantize--round-f32 (aref decoded index)))
                     (difference (- (float y) (float x))))
                (cond
                 ((and values activations)
                  (let* ((weight (max 0.0
                                      (nl-llm-quantize--round-f32
                                       (aref values index))))
                         (activation (float (nl-llm-quantize--round-f32
                                             (aref activations index))))
                         (variance (max 0.0 (- (float (nl-llm-quantize--round-f32
                                                     (aref values index)))
                                              (* activation activation)))))
                    (setq norm (+ norm (* variance (float x) (float x)))
                          error-sum (+ error-sum (* weight difference difference))
                          bias-sum (+ bias-sum (* activation (float x)))
                          bias-error (+ bias-error (* activation difference)))))
                 (values
                  (let* ((weight (max 0.0
                                      (nl-llm-quantize--round-f32
                                       (aref values index))))
                         (weighted-x (nl-llm-quantize--round-f32 (* weight x))))
                    (setq norm
                          (+ norm (nl-llm-quantize--round-f32 (* weighted-x x)))
                          error-sum (+ error-sum (* weight difference difference)))))
                 (t
                  (setq norm (+ norm (nl-llm-quantize--round-f32 (* x x)))
                        error-sum (+ error-sum (* difference difference)))))))
            (when (and values activations)
              (setq norm (+ norm (* bias-sum bias-sum))
                    error-sum (+ error-sum (* bias-error bias-error))))
            (push (if (> norm 1.0e-12) (/ error-sum norm) 0.0) row-scores)
            (setq count (1+ count))))
        (when (> count 0)
          (let* ((trim (if (< count 100) 0 (/ count 100)))
                 (scores (if (= trim 0)
                             (nreverse row-scores)
                           (vconcat (nreverse row-scores))))
                 (_first-cut
                  (when (> trim 0)
                    (nl-llm-quantize--target-score-introselect
                     scores trim 0 count)))
                 (_last-cut
                  (when (> trim 0)
                    (nl-llm-quantize--target-score-introselect
                     scores (- count trim) trim count)))
                 (score-sum
                  (if (= trim 0)
                      (cl-loop for score in scores sum score)
                    (cl-loop for index from trim below (- count trim)
                             sum (aref scores index)))))
            (setq total (+ total (* (/ score-sum (float (- count (* 2 trim))))
                                    (plist-get slice :n-rows))))))))
    (list :error total :mse total)))

(defun nl-llm-quantize-target-score-wce-rows (slices)
  "Score quantized rows with the b13726 weighted cosine error.
Each slice is a plist with positive :n-rows, a binary32 :values vector, and
:rows whose :source and :dequantized vectors have equal positive length.
Return the unnormalized tensor score in :error and :wce."
  (unless (and (listp slices)
               (cl-every
                (lambda (slice)
                  (and (integerp (plist-get slice :n-rows))
                       (> (plist-get slice :n-rows) 0)
                       (let ((values (plist-get slice :values)))
                         (and (vectorp values) (cl-every #'numberp values)))
                       (listp (plist-get slice :rows))
                       (cl-every
                        (lambda (row)
                          (let ((source (plist-get row :source))
                                (decoded (plist-get row :dequantized)))
                            (and (vectorp source) (vectorp decoded)
                                 (> (length source) 0)
                                 (= (length source) (length decoded))
                                 (cl-every #'numberp source)
                                 (cl-every #'numberp decoded))))
                        (plist-get slice :rows))))
                slices))
    (error "Invalid target WCE rows"))
  (let ((total 0.0))
    (dolist (slice slices)
      (let ((values (plist-get slice :values))
            (row-sum 0.0) (row-count 0))
        (dolist (row (plist-get slice :rows))
          (let ((source (plist-get row :source))
                (decoded (plist-get row :dequantized))
                (dot 0.0) (nx 0.0) (ny 0.0))
            (unless (= (length values) (length source))
              (error "Target WCE weight length mismatch"))
            (dotimes (index (length source))
              (let* ((weight (max 0.0
                                  (float (nl-llm-quantize--round-f32
                                          (aref values index)))))
                     (x (float (nl-llm-quantize--round-f32
                                (aref source index))))
                     (y (float (nl-llm-quantize--round-f32
                                (aref decoded index))))
                     (weighted-y (* y weight)))
                (setq dot (+ dot (* x weighted-y))
                      ny (+ ny (* y weighted-y))
                      nx (+ nx (* x x weight)))))
            (let* ((product (* nx ny))
                   (similarity
                    (if (<= product 1.0e-12)
                        (if (and (<= nx 1.0e-12) (<= ny 1.0e-12)) 1.0 0.0)
                      (/ dot (sqrt product))))
                   (similarity (min 1.0 (max -1.0 similarity))))
              (setq row-sum (+ row-sum (- 1.0 similarity))
                    row-count (1+ row-count)))))
        (when (> row-count 0)
          (setq total (+ total (* (/ row-sum (float row-count))
                                  (plist-get slice :n-rows)))))))
    (list :error total :wce total)))

(defun nl-llm-quantize--target-winsorize-values (values)
  "Return the b13726 log-MAD-capped copy of float vector VALUES."
  (let* ((width (length values))
         (positive (vconcat
                    (cl-loop for value across values
                             when (> (nl-llm-quantize--round-f32 value) 0.0)
                             collect (nl-llm-quantize--round-f32
                                      (log (nl-llm-quantize--round-f32 value))))))
         (count (length positive))
         (middle (/ count 2)))
    (if (or (< count 8) (< count (/ width 2)))
        values
      (nl-llm-quantize--target-score-introselect positive middle 0 count)
      (let* ((median (aref positive middle))
             (deviations
              (vconcat
               (cl-loop for value across positive
                        collect (nl-llm-quantize--round-f32
                                 (abs (- (nl-llm-quantize--round-f32 value)
                                         median)))))))
        (nl-llm-quantize--target-score-introselect deviations middle 0 count)
        (let* ((mad (aref deviations middle))
               (limit (nl-llm-quantize--round-f32
                       (* (nl-llm-quantize--round-f32 1.0e-6)
                          (max 1.0 (abs median))))))
          (if (<= mad limit)
              values
            (let* ((scaled-mad
                    (nl-llm-quantize--round-f32
                     (* (nl-llm-quantize--round-f32 1.4826) mad)))
                   (four-mad
                    (nl-llm-quantize--round-f32
                     (* (nl-llm-quantize--round-f32 4.0) scaled-mad)))
                   (cap (nl-llm-quantize--exp-f32
                         (nl-llm-quantize--round-f32 (+ median four-mad))))
                   (result (copy-sequence values)))
              (cl-loop for index from 0 below width do
                (aset result index
                      (min (nl-llm-quantize--round-f32 (aref result index)) cap)))
              result)))))))

(defun nl-llm-quantize-target-score-candidates
    (tensor-name slices types &optional imatrix quality-scale)
  "Quantize sampled SLICES with each candidate TYPE and return score records.
Each slice plist supplies positive :n-rows, a :rows list of float vectors,
and optional per-column :values and :activations vectors.  TYPES are GGML
type names or IDs.  IMATRIX, when present, is a per-column weight vector used
for all rows.  Types requiring an importance matrix are omitted when none is
  provided.  QUALITY-SCALE multiplies the final candidate score.
Angle-sensitive attention query/key tensors use weighted cosine error when
both values and activations are available; other tensors use
normalized MSE.  The returned records use b13726 enum IDs, row byte counts,
BPW, and score fields accepted by `nl-llm-quantize-plan-target-candidates'."
  (unless (and (stringp tensor-name) (listp slices) (listp types)
               (or (null imatrix)
                   (and (vectorp imatrix) (cl-every #'numberp imatrix)))
               (cl-every
                (lambda (slice)
                  (and (integerp (plist-get slice :n-rows))
                       (> (plist-get slice :n-rows) 0)
                       (listp (plist-get slice :rows))
                       (cl-every
                        (lambda (row)
                          (and (vectorp row) (> (length row) 0)
                               (cl-every #'numberp row)))
                        (plist-get slice :rows))))
                slices))
    (error "Invalid target candidate scoring inputs"))
  (let* ((first-row (car (plist-get (car slices) :rows)))
         (width (and first-row (length first-row)))
         (angle-sensitive
          (cl-some (lambda (fragment) (string-match-p (regexp-quote fragment)
                                                       tensor-name))
                   '("attn_q.weight" "attn_k.weight" "attn_qkv.weight"
                     "attn_q_a.weight" "attn_q_b.weight")))
         (wce (and angle-sensitive
                   (cl-every (lambda (slice)
                               (and (vectorp (plist-get slice :values))
                                    (vectorp (plist-get slice :activations))))
                             slices)))
         (prepared-slices
          (mapcar (lambda (slice)
                    (let ((copy (copy-sequence slice))
                          (values (plist-get slice :values)))
                      (when values
                        (setq copy (plist-put copy :score-values
                                              (nl-llm-quantize--target-winsorize-values
                                               values))))
                      copy)) slices))
         (records nil))
    (unless (and width
                 (cl-every
                  (lambda (slice)
                    (cl-every (lambda (row) (= (length row) width))
                              (plist-get slice :rows)))
                  slices))
      (error "Target candidate slices need equally sized nonempty rows"))
    (when (and imatrix (/= (length imatrix) width))
      (error "Target candidate importance matrix width mismatch"))
    (dolist (type types)
      (let* ((descriptor (nl-llm-ggml-type type))
             (name (plist-get descriptor :name))
             (block (plist-get descriptor :block))
             (block-bytes (plist-get descriptor :bytes))
             (weights (or imatrix
                          (and prepared-slices
                               (cl-every (lambda (slice)
                                           (or (plist-get slice :imatrix)
                                               (plist-get slice :values)))
                                         prepared-slices))))
             (type-symbol (intern name))
             (id (car (rassq type-symbol nl-llm-ggml--enum-names))))
        (unless id (error "GGML type has no b13726 enum ID: %s" name))
        (when (and (not (and (nl-llm-ggml-quantize-requires-imatrix type)
                             (null weights)))
                   (/= (% width block) 0))
          (error "Candidate %s block width %d does not divide row width %d"
                 name block width))
        (unless (and (nl-llm-ggml-quantize-requires-imatrix type)
                     (null weights))
          (let ((scored-slices nil) (bytes 0))
            (dolist (slice prepared-slices)
              (let* ((raw-values (plist-get slice :values))
                     (values (plist-get slice :score-values))
                     (slice-weights
                      (or imatrix (and wce raw-values)
                          values (plist-get slice :imatrix)))
                     (activations (plist-get slice :activations))
                     (rows nil))
                (when (and slice-weights (/= (length slice-weights) width))
                  (error "Target candidate importance matrix width mismatch"))
                (dolist (source (plist-get slice :rows))
                  (let* ((encoded (nl-llm-ggml-encode type source slice-weights))
                         (decoded (nl-llm-ggml-decode type encoded width)))
                    (push (list :source source :dequantized decoded) rows)))
                (setq rows (nreverse rows)
                      bytes (+ bytes (* (plist-get slice :n-rows)
                                        (/ (* width block-bytes) block))))
                (push (list :n-rows (plist-get slice :n-rows)
                            :rows rows :values values :activations activations)
                      scored-slices)))
            (setq scored-slices (nreverse scored-slices))
            (let* ((score (if wce
                              (nl-llm-quantize-target-score-wce-rows scored-slices)
                            (nl-llm-quantize-target-score-mse-rows scored-slices)))
                   (bpw (nl-llm-quantize--round-f32
                         (/ (float (* block-bytes 8)) block)))
                   (error-score (plist-get score :error))
                   (inner-product-sensitive
                    (cl-some (lambda (fragment)
                               (string-match-p (regexp-quote fragment) tensor-name))
                             '("attn_q" "attn_k" "attn_o" "attn_v"))))
              (when inner-product-sensitive
                (let* ((power (nl-llm-quantize--round-f32
                               (expt 2.0 (nl-llm-quantize--round-f32
                                         (- 3.0 bpw)))))
                       (half-power (nl-llm-quantize--round-f32
                                    (* (nl-llm-quantize--round-f32 0.5) power)))
                       (factor (nl-llm-quantize--round-f32 (+ 1.0 half-power))))
                  (setq error-score (* error-score factor))))
              (when quality-scale
                (setq error-score
                      (* error-score
                         (float (nl-llm-quantize--round-f32 quality-scale)))))
              (push (list :type id :type-name name :bytes bytes :bpw bpw
                          :error error-score
                          :mse (plist-get score :mse) :wce (plist-get score :wce))
                    records))))))
    (nreverse records)))

(defun nl-llm-quantize-target-compatible-candidate-types
    (columns types &optional values-available ignored-types)
  "Filter and normalize target candidate TYPES for first-dimension COLUMNS.
VALUES-AVAILABLE indicates that the tensor has `values_data', which b13726
requires to score any IQ type.  IGNORED-TYPES contains GGML names or IDs.
Each requested type is first checked against the ignore list, then replaced
with b13726's compatible fallback when its block size does not divide COLUMNS.
The fallback is checked against the ignore list too.  Return unique compatible
GGML enum IDs in ascending order, matching `target_bpw_type'."
  (unless (and (integerp columns) (> columns 0) (listp types)
               (or (null ignored-types) (listp ignored-types)))
    (error "Invalid target candidate compatibility inputs"))
  (let* ((ignored (make-hash-table :test 'eql))
         (iq-types '("iq1_s" "iq1_m" "iq2_xxs" "iq2_xs" "iq2_s"
                     "iq3_xxs" "iq3_s" "iq4_nl" "iq4_xs"))
         (accepted (make-hash-table :test 'eql)))
    (dolist (type ignored-types)
      (puthash (car (rassq (intern (plist-get (nl-llm-ggml-type type) :name))
                           nl-llm-ggml--enum-names)) t ignored))
    (dolist (type types)
      (let* ((name (plist-get (nl-llm-ggml-type type) :name))
             (symbol (intern name))
             (type-id (car (rassq symbol nl-llm-ggml--enum-names))))
        (unless type-id (error "GGML candidate has no b13726 enum ID: %s" name))
        (unless (or (gethash type-id ignored)
                    (and (member name iq-types) (not values-available)))
          (let* ((compatible (nl-llm-quantize-compatible-type-for symbol columns))
                 (compatible-name (plist-get (nl-llm-ggml-type compatible) :name))
                 (compatible-id
                  (car (rassq (intern compatible-name)
                              nl-llm-ggml--enum-names))))
            (unless (gethash compatible-id ignored)
              (puthash compatible-id t accepted))))))
    (let (result)
      (maphash (lambda (type-id _present) (push type-id result)) accepted)
      (sort result #'<))))

(defun nl-llm-quantize-target-score-gguf-tensor
    (directory tensor types &optional values activations ignored-types quality-scale)
  "Sample TENSOR from GGUF DIRECTORY and score compatible candidate TYPES.
VALUES and ACTIVATIONS are optional per-column or per-slice float vectors.
IGNORED-TYPES are GGML names or IDs removed before and after compatibility
fallback.  QUALITY-SCALE is a caller-supplied multiplier for probe or model
statistics.  Return sampling metadata, decoded slices, and candidate score
records.  This composes `nl-llm-quantize-target-sample-gguf-tensor',
`nl-llm-quantize-target-compatible-candidate-types', and
`nl-llm-quantize-target-score-candidates'."
  (let* ((sampled
          (nl-llm-quantize-target-sample-gguf-tensor
           directory tensor (not (null activations)) values activations))
         (dimensions (plist-get tensor :dimensions))
         (candidates
          (nl-llm-quantize-target-compatible-candidate-types
           (car dimensions) types (not (null values)) ignored-types))
         (scores
          (nl-llm-quantize-target-score-candidates
           (plist-get tensor :name) (plist-get sampled :slices) candidates
           nil quality-scale)))
    (list :rows-per-slice (plist-get sampled :rows-per-slice)
          :indices (plist-get sampled :indices)
          :slices (plist-get sampled :slices)
          :candidates scores)))

(defun nl-llm-quantize--target-tensor-side-data (table name)
  "Look up tensor NAME in a hash TABLE or an alist TABLE."
  (cond
   ((hash-table-p table) (gethash name table))
   ((listp table) (cdr (assoc-string name table t)))
   ((null table) nil)
   (t (error "Target tensor side data must be a hash table or alist"))))

(defun nl-llm-quantize-gguf-effective-dimensions (dimensions)
  "Return the GGML dimension count for GGUF DIMENSIONS.
GGUF records pad dimension vectors with trailing ones; b13726's
`ggml_n_dims' ignores those dimensions."
  (unless (and (listp dimensions) (> (length dimensions) 0)
               (cl-every (lambda (dimension)
                           (and (integerp dimension) (> dimension 0))) dimensions))
    (error "Invalid GGUF tensor dimensions"))
  (let ((count (length dimensions)) (tail (reverse dimensions)))
    (while (and (> count 1) (= (car tail) 1))
      (setq tail (cdr tail) count (1- count)))
    count))

(defun nl-llm-quantize-target-score-gguf-directory
    (directory types &optional values activations ignored-types quality-scales
               options progress-callback skip-names)
  "Sample and score quantizable tensors in GGUF DIRECTORY.
TYPES is the candidate type list.  VALUES, ACTIVATIONS, and QUALITY-SCALES
are optional hash tables or alists from tensor names to vectors or numeric
scales.  IGNORED-TYPES are removed by the per-tensor candidate resolver.
OPTIONS may supply :only-copy, :quantize-output, :position-embedding-name,
and :token-types-name.  PROGRESS-CALLBACK, when non-nil, receives the ordered
prefix of completed score records after each tensor.  SKIP-NAMES are tensors
whose scores are supplied by a checkpoint."
  (unless (and (listp directory) (listp types)
               (or (null options) (listp options))
               (or (null progress-callback) (functionp progress-callback))
               (or (null skip-names) (cl-every #'stringp skip-names)))
    (error "Invalid GGUF target directory scoring inputs"))
  (let* ((context (nl-llm-quantize--gguf-mix-context directory options nil))
         (architecture (plist-get context :architecture))
         (position-name (or (plist-get options :position-embedding-name)
                            (plist-get context :position-embedding-name)))
         (token-name (or (plist-get options :token-types-name)
                         (plist-get context :token-types-name)))
         (result nil))
    (dolist (tensor (plist-get directory :tensors))
      (let* ((name (plist-get tensor :name))
             (dimensions (nl-llm-quantize-gguf-effective-dimensions
                          (plist-get tensor :dimensions))))
        (when (and (stringp name)
                   (not (member name skip-names))
                   (memq dimensions '(2 3))
                   (nl-llm-quantize-tensor-allows-quantization
                    name dimensions architecture
                    (plist-get options :only-copy)
                    (plist-get options :quantize-output)
                    position-name token-name))
          (let* ((value-vector
                  (nl-llm-quantize--target-tensor-side-data values name))
                 (activation-vector
                  (nl-llm-quantize--target-tensor-side-data activations name))
                 (quality-scale
                  (nl-llm-quantize--target-tensor-side-data quality-scales name))
                 (scored
                  (nl-llm-quantize-target-score-gguf-tensor
                   directory tensor types value-vector activation-vector
                   ignored-types quality-scale)))
            (push (append (list :name name
                                :n-elements (plist-get tensor :elements))
                          scored)
                  result)
            (when progress-callback
              (funcall progress-callback (nreverse (copy-sequence result))))))))
    (nreverse result)))

(defun nl-llm-quantize-target-plan-gguf-directory
    (directory options scored-tensors &optional pinned probed-names)
  "Plan a GGUF target-size/BPW selection from SCORED-TENSORS.
SCORED-TENSORS are the records returned by
`nl-llm-quantize-target-score-gguf-directory'.  PINNED is a list of plists
with :name and :type; those tensor bytes are fixed at that type.  PROBED-NAMES
are tensors whose measured scores bypass automatic quality-priority boosts.
The function accounts for non-scored tensor bytes and GGUF metadata, applies
the reference boosts, and returns the b13726 target-plan plist with named
selections suitable for `nl-llm-quantize-convert-gguf-file'."
  (unless (and (listp directory) (listp options) (listp scored-tensors)
               (or (null pinned) (listp pinned))
               (or (null probed-names)
                   (cl-every #'stringp probed-names)))
    (error "Invalid GGUF target plan inputs"))
  (let ((score-table (make-hash-table :test 'equal))
        (pin-table (make-hash-table :test 'equal))
        (tensor-table (make-hash-table :test 'equal))
        (scored nil) (n-elements 0) (nonquant-bytes 0)
        (pinned-bytes 0) (pinned-min-bytes 0))
    (dolist (tensor (plist-get directory :tensors))
      (let ((name (plist-get tensor :name)))
        (unless (stringp name) (error "GGUF tensor has no name"))
        (when (gethash name tensor-table)
          (error "GGUF directory repeats tensor %s" name))
        (puthash name tensor tensor-table)
        (setq n-elements (+ n-elements (plist-get tensor :elements)))))
    (dolist (score scored-tensors)
      (let ((name (plist-get score :name)))
        (unless (and (stringp name) (gethash name tensor-table)
                     (listp (plist-get score :candidates))
                     (plist-get score :candidates))
          (error "Invalid or unknown GGUF target score record %S" name))
        (when (gethash name score-table)
          (error "GGUF target score repeats tensor %s" name))
        (unless (= (plist-get score :n-elements)
                   (plist-get (gethash name tensor-table) :elements))
          (error "GGUF target score element count mismatch for %s" name))
        (let ((normalized (copy-sequence score)))
          ;; The candidate pool is defined by llama-quant.cpp in type-ID
          ;; order, while the budget allocator requires byte-sorted rows.
          (plist-put
           normalized :candidates
           (sort (copy-sequence (plist-get score :candidates))
                 (lambda (left right)
                   (let ((left-bytes (plist-get left :bytes))
                         (right-bytes (plist-get right :bytes)))
                     (if (= left-bytes right-bytes)
                         (< (plist-get left :type) (plist-get right :type))
                       (< left-bytes right-bytes))))))
          (puthash name normalized score-table))))
    (dolist (pin pinned)
      (let ((name (plist-get pin :name))
            (type (plist-get pin :type)))
        (unless (and (stringp name) (gethash name tensor-table)
                     (nl-llm-ggml-type type))
          (error "Invalid or unknown pinned GGUF target tensor %S" name))
        (when (or (gethash name pin-table) (gethash name score-table))
          (error "GGUF target tensor is repeated or both pinned and scored: %s"
                 name))
        (puthash name type pin-table)))
    (maphash
     (lambda (name tensor)
       (let ((score (gethash name score-table))
             (pin-type (gethash name pin-table)))
         (cond
          (score
           (push (list :name name
                       :n-elements (plist-get score :n-elements)
                       :candidates (plist-get score :candidates))
                 scored))
          (pin-type
           (let* ((description (nl-llm-ggml-type pin-type))
                  (block (plist-get description :block))
                  (elements (plist-get tensor :elements)))
             (unless (= (% (car (plist-get tensor :dimensions)) block) 0)
               (error "Pinned type %s is incompatible with tensor %s"
                      (plist-get description :name) name))
             (when (memq pin-type '(f8_e4m3 nvfp4))
               (error "Cannot pin %s to %s without an external scale"
                      name (plist-get description :name)))
             (let ((bytes (* (/ elements block)
                             (plist-get description :bytes))))
               (setq pinned-bytes (+ pinned-bytes bytes)
                     pinned-min-bytes (+ pinned-min-bytes bytes)))))
          (t (setq nonquant-bytes
                   (+ nonquant-bytes (plist-get tensor :byte-size)))))))
     tensor-table)
    (setq scored (nreverse scored))
    (let* ((candidate-bytes
            (mapcar (lambda (tensor)
                      (mapcar (lambda (candidate)
                                (plist-get candidate :bytes))
                              (plist-get tensor :candidates)))
                    scored))
           (budget-info
            (nl-llm-quantize-target-budget
             options n-elements nonquant-bytes (plist-get directory :data-start)
             candidate-bytes pinned-bytes pinned-min-bytes))
           (context (nl-llm-quantize--gguf-mix-context directory options nil))
           (boosted
            (nl-llm-quantize-target-apply-boosts
             scored (plist-get budget-info :budget-bytes)
             (plist-get context :tied-embeddings) probed-names))
           (plan
            (nl-llm-quantize-plan-target-candidates
             options n-elements nonquant-bytes (plist-get directory :data-start)
             (plist-get boosted :tensors) pinned-bytes pinned-min-bytes)))
      (setq plan (plist-put plan :global-bpw (plist-get boosted :global-bpw)))
      (setq plan
            (plist-put
             plan :target-selections
             (mapcar (lambda (candidate)
                       (list :name (plist-get candidate :name)
                             :type (plist-get candidate :type)))
                     (plist-get plan :candidates))))
      (setq plan (plist-put plan :nonquant-bytes nonquant-bytes))
      (setq plan (plist-put plan :metadata-bytes
                            (plist-get directory :data-start)))
      (setq plan (plist-put plan :pinned-bytes pinned-bytes))
      plan)))

(defun nl-llm-quantize--target-imatrix-activation-table (matrix)
  "Extract normalized tensor activation vectors from parsed imatrix MATRIX."
  (let ((table (make-hash-table :test 'equal))
        (entries (and (listp matrix) (plist-get matrix :entries)))
        (legacy (and (listp matrix)
                     (eq (plist-get matrix :format) 'legacy))))
    (dolist (entry entries)
      (let* ((name (car entry))
             (normalized
              (nl-llm-quantize-imatrix-normalize-entry (cdr entry) legacy))
             (values (plist-get normalized :activations)))
        (when values (puthash name values table))))
    table))

(defun nl-llm-quantize--target-remap-side-data (directory table mapped)
  "Rekey imatrix TABLE from original names to DIRECTORY tensor names.
MAPPED is the inverse layer map accepted by
`nl-llm-quantize-remap-imatrix-tensor-name'."
  (if (null mapped) table
    (let ((result (make-hash-table :test 'equal)))
      (dolist (tensor (plist-get directory :tensors))
        (let* ((name (plist-get tensor :name))
               (original
                (nl-llm-quantize-remap-imatrix-tensor-name name mapped))
               (value (nl-llm-quantize--target-tensor-side-data table original)))
          (when value (puthash name value result))))
      result)))

(defun nl-llm-quantize-target-cached-scores
    (directory state &optional ignored-types locked-names)
  "Convert decoded checkpoint STATE records into target score records.
DIRECTORY is the current parsed GGUF model.  IGNORED-TYPES are GGML names or
IDs removed by `--target-exclude'.  LOCKED-NAMES lists tensors that may use
the current GGUF type if exclusion removes every cached candidate.  Missing
checkpoint tensor names are skipped like b13726's cache lookup; scores for
present names retain their stored byte/error values."
  (let ((records (plist-get state :records))
        (tensor-table (make-hash-table :test 'equal))
        (seen (make-hash-table :test 'equal))
        (ignored nil)
        (locked (or locked-names nil))
        (result nil))
    (unless (and (listp directory) (listp state) (listp records)
                 (listp ignored-types) (listp locked))
      (error "Invalid cached target score inputs"))
    (setq ignored
          (mapcar (lambda (type)
                    (if (integerp type) type
                      (let* ((name (downcase
                                    (if (symbolp type) (symbol-name type) type)))
                             (entry
                              (cl-find name nl-llm-ggml--enum-names
                                       :key (lambda (item)
                                              (symbol-name (cdr item)))
                                       :test #'string=)))
                        (car entry))))
                  ignored-types))
    (dolist (tensor (plist-get directory :tensors))
      (puthash (plist-get tensor :name) tensor tensor-table))
    (dolist (record records)
      (let* ((name (plist-get record :name))
             (tensor (gethash name tensor-table))
             (candidates
              (cl-remove-if
               (lambda (candidate) (memq (plist-get candidate :type) ignored))
               (mapcar
                (lambda (candidate)
                  (let* ((copy (copy-sequence candidate))
                         (type (plist-get copy :type))
                         (id (if (integerp type) type
                               (car (rassq type nl-llm-ggml--enum-names)))))
                    (unless id (error "Invalid cached candidate type %S" type))
                    (plist-put copy :type id)))
                (plist-get record :candidates)))))
        (when (and tensor (not (gethash name seen)))
          (puthash name t seen)
          (when (and (null candidates) (member name locked))
            (let ((type (plist-get tensor :type)))
              (setq candidates
                    (list (list :type type
                                :bytes (plist-get tensor :byte-size)
                                :bpw (/ (* 8.0 (plist-get tensor :byte-size))
                                        (float (plist-get tensor :elements)))
                                :error 0.0)))))
          (unless candidates
            (error "Tensor %s has no checkpoint candidates after exclusion"
                   name))
          (push (list :name name :n-elements (plist-get tensor :elements)
                      :candidates candidates)
                result))))
    (nreverse result)))

(defun nl-llm-quantize-target-score-state-records (scores probed)
  "Convert ordered target SCORES to b13726 checkpoint records.
PROBED stores the pre-pruning candidate evaluations; ordinary checkpoints
store the Pareto-simplified candidate list."
  (mapcar
   (lambda (score)
     (let* ((raw (plist-get score :candidates))
            (pareto (nl-llm-quantize-simplify-pareto-candidates raw)))
       (unless pareto (error "Target score has no checkpoint candidates"))
       (list :name (plist-get score :name) :choice 0
             :min-bpw (plist-get (car pareto) :bpw)
             :max-bpw (plist-get (car (last pareto)) :bpw)
             :n-elements (plist-get score :n-elements)
             :candidates (if probed raw pareto))))
   scores))

(defun nl-llm-quantize--target-merge-scores (directory cached fresh)
  "Merge CACHED and freshly scored records in DIRECTORY tensor order."
  (let ((table (make-hash-table :test 'equal)) (result nil))
    (dolist (score (append cached fresh))
      (puthash (plist-get score :name) score table))
    (dolist (tensor (plist-get directory :tensors))
      (let ((score (gethash (plist-get tensor :name) table)))
        (when score (push score result))))
    (nreverse result)))

(defun nl-llm-quantize-target-plan-gguf-model
    (directory options &optional imatrix pinned mapped cached-state
               original-directory)
  "Build a b13726 target plan for GGUF DIRECTORY using OPTIONS.
IMATRIX is a path, a parsed imatrix result, or a tensor-name weight map.
PINNED is an optional list of :name/:type plists.  MAPPED is an optional
original-layer to replacement-layer map.  The reference candidate pool is
used; normalized imatrix values and activations feed the scorer, and usable
DKL rows scale measured candidate errors after inverse layer remapping.
Return the plan and scoring diagnostics.  CACHED-STATE may be a compatible
decoded checkpoint plist; its saved candidates replace tensor rescoring.
ORIGINAL-DIRECTORY preserves original metadata for model identity after layer
pruning.  When :state-file is enabled, a compatible file is loaded and used."
  (nl-llm-quantize-validate-target-options options)
  (unless imatrix
    (error "--target-bpw/--target-size require an imatrix but none was provided"))
  (unless (and (or (null (plist-get options :target-progress-callback))
                   (functionp (plist-get options :target-progress-callback)))
               (or (null (plist-get options :target-interrupt-check))
                   (functionp (plist-get options :target-interrupt-check))))
    (error "Target progress and interrupt hooks must be functions"))
  (let* ((matrix (if (stringp imatrix)
                     (nl-llm-quantize-read-imatrix-file imatrix) imatrix))
         (matrix-record (and (listp matrix)
                             (plist-member matrix :entries)))
         (raw-values
          (and imatrix (nl-llm-quantize-imatrix-weight-table matrix)))
         (raw-activations
          (and matrix-record
               (nl-llm-quantize--target-imatrix-activation-table matrix)))
         (values (and raw-values
                      (nl-llm-quantize--target-remap-side-data
                       directory
                       (nl-llm-quantize-filter-imatrix-weights
                        raw-values options)
                       mapped)))
         (activations (and raw-activations
                           (nl-llm-quantize--target-remap-side-data
                            directory
                            (nl-llm-quantize-filter-imatrix-weights
                             raw-activations options)
                            mapped)))
         (ignored (plist-get options :target-exclude))
         (prepared (nl-llm-quantize-prepare-probes
                    (if matrix-record matrix nil) options))
         (state-load
          (and (plist-member options :state-file)
               (nl-llm-quantize-load-gguf-target-state
                directory matrix options mapped original-directory)))
         (usable-state
          (or cached-state
              (and (eq (plist-get state-load :status) 'loaded)
                   (plist-get state-load :state))))
         (progress-callback (plist-get options :target-progress-callback))
         (interrupt-check (plist-get options :target-interrupt-check))
         (cached-scores
          (and usable-state
               (eq (plist-get usable-state :probed)
                   (equal (plist-get prepared :scoring) "measured"))
               (nl-llm-quantize-target-cached-scores
                directory usable-state ignored
                (mapcar (lambda (pin) (plist-get pin :name)) pinned))))
         (fresh-scores
          (nl-llm-quantize-target-score-gguf-directory
           directory nl-llm-quantize-target-candidate-type-pool
           values activations ignored nil options
           (lambda (prefix)
             (when progress-callback (funcall progress-callback prefix))
             (when (or (and interrupt-check (funcall interrupt-check))
                       (and (boundp 'quit-flag)
                            (symbol-value 'quit-flag)))
               (when (and state-load (not ignored))
                 (nl-llm-quantize-save-state-file
                  (list :model-id (plist-get state-load :model-id)
                        :probed (plist-get state-load :probed)
                        :records
                        (nl-llm-quantize-target-score-state-records
                         (nl-llm-quantize--target-merge-scores
                          directory cached-scores prefix)
                         (plist-get state-load :probed)))
                  (plist-get state-load :path)))
               (when (and (boundp 'quit-flag) (symbol-value 'quit-flag))
                 (set 'quit-flag nil))
               (signal 'quit nil)))
           (mapcar (lambda (score) (plist-get score :name)) cached-scores)))
         (scores (nl-llm-quantize--target-merge-scores
                  directory cached-scores fresh-scores))
         (mode (plist-get prepared :scoring))
         (probe-result nil)
         (probed-names nil))
    (when (and (equal mode "measured") (plist-get prepared :probes))
      (let* ((probe-tensors
              (mapcar
               (lambda (score)
                 (let* ((tensor
                         (cl-find (plist-get score :name)
                                  (plist-get directory :tensors)
                                  :key (lambda (item) (plist-get item :name))
                                  :test #'string=))
                        (probe-type
                         (nl-llm-quantize-compatible-type-for
                          'q2_k (car (plist-get tensor :dimensions)))))
                   (list :name (plist-get score :name)
                         :probe-name
                         (nl-llm-quantize-remap-imatrix-tensor-name
                          (plist-get score :name) mapped)
                         :probe-type probe-type
                         :candidates (plist-get score :candidates))))
               scores))
             (scales
              (nl-llm-quantize-target-probe-scales
               probe-tensors (plist-get prepared :probes) ignored))
             (scale-table (make-hash-table :test 'equal)))
        (dolist (entry (plist-get scales :scales))
          (puthash (car entry) (cdr entry) scale-table))
        (setq scores
              (mapcar
               (lambda (score)
                 (let ((scale (gethash (plist-get score :name) scale-table)))
                   (if (not scale) score
                     (let ((copy (copy-sequence score)))
                       (plist-put
                        copy :candidates
                        (mapcar
                         (lambda (candidate)
                           (let ((item (copy-sequence candidate)))
                             (plist-put item :error
                                        (* (plist-get item :error) scale))
                             item))
                         (plist-get score :candidates)))
                       copy))))
               scores))
        (setq probed-names
              (mapcar (lambda (score) (plist-get score :tensor))
                      (plist-get scales :scores)))
        (setq probe-result scales)))
    (let ((plan (nl-llm-quantize-target-plan-gguf-directory
                 directory options scores pinned probed-names)))
      (setq plan (plist-put plan :scoring-mode mode))
      (setq plan (plist-put plan :probe-scales
                            (and probe-result (plist-get probe-result :scales))))
      (setq plan (plist-put plan :unprobed-tensors
                            (and probe-result
                                 (plist-get probe-result :unprobed))))
      (setq plan (plist-put plan :ignored-probe-count
                            (plist-get prepared :ignored-count)))
      (when state-load
        (setq plan (plist-put plan :state-file (plist-get state-load :path))
              plan (plist-put plan :state-load-status
                              (plist-get state-load :status))
              plan (plist-put plan :state-load-reason
                              (plist-get state-load :reason))))
      plan)))

(defun nl-llm-quantize-target-squash-kappa (kappa)
  "Map b13726 condition-number KAPPA to its bounded float32 multiplier.
Finite positive inputs use the `target_bpw_type' mapping
`1 + 4 * tanh (0.15 * log kappa)'.  Non-finite inputs return 5.0f.  This is a
quality multiplier for `nl-llm-quantize-target-score-candidates'."
  (if (or (not (numberp kappa))
          (not (= kappa kappa))
          (> (abs kappa) 3.4028234663852886e38))
      5.0
    (let* ((f32 #'nl-llm-quantize--round-f32)
           (value (funcall f32 kappa)))
      (if (= value 0.0)
          -3.0
        (let* ((log-value (funcall f32 (log value)))
               (scaled (funcall f32
                                (* (funcall f32 0.15) log-value)))
               (magnitude (abs scaled))
               (negative-exp (exp (* -2.0 magnitude)))
               (tanh-magnitude (/ (- 1.0 negative-exp)
                                  (+ 1.0 negative-exp)))
               (tanh-value
                (funcall f32 (if (< scaled 0.0) (- tanh-magnitude)
                               tanh-magnitude)))
               (offset (funcall f32 (* (funcall f32 4.0) tanh-value))))
          (funcall f32 (+ (funcall f32 1.0) offset)))))))

(defun nl-llm-quantize-target--f32-sqrt (value)
  "Return correctly rounded float32 SQRT of nonnegative VALUE.
Correct a possible double-rounding boundary by comparing the exact float32
midpoint squared against VALUE."
  (let* ((x (nl-llm-quantize--round-f32 value))
         (candidate (nl-llm-quantize--round-f32 (sqrt x)))
         (bits (nl-llm-ggml--float-to-f32-bits candidate)))
    (cond
     ((= x 0.0) 0.0)
     ((< x 0.0) (error "Float32 square root requires a nonnegative value"))
     ((= (* candidate candidate) x) candidate)
     ((< (* candidate candidate) x)
      (let* ((next-bits (1+ bits))
             (next (aref (nl-llm-ggml-decode
                          'f32 (nl-llm-quantize--gguf-pack-uint next-bits 4) 1)
                         0))
             (midpoint (* 0.5 (+ candidate next)))
             (threshold (* midpoint midpoint)))
        (cond ((> x threshold) next)
              ((< x threshold) candidate)
              ((= (% bits 2) 0) candidate)
              (t next))))
     (t
      (let* ((previous-bits (1- bits))
             (previous (aref (nl-llm-ggml-decode
                              'f32 (nl-llm-quantize--gguf-pack-uint
                                   previous-bits 4) 1)
                             0))
             (midpoint (* 0.5 (+ previous candidate)))
             (threshold (* midpoint midpoint)))
        (cond ((< x threshold) previous)
              ((> x threshold) candidate)
              ((= (% previous-bits 2) 0) previous)
              (t candidate)))))))

(defun nl-llm-quantize-target--f32-log (value)
  "Return glibc-compatible float32 natural logarithm of positive VALUE.
This ports glibc 2.41's single-precision table reduction and polynomial."
  (let* ((x (nl-llm-quantize--round-f32 value))
         (ix (nl-llm-ggml--float-to-f32-bits x)))
    (unless (> x 0.0)
      (error "Float32 logarithm requires a positive value"))
    (if (= ix #x3f800000)
        0.0
      (let* ((ix (if (< ix #x00800000)
                     (logand (- (nl-llm-ggml--float-to-f32-bits (* x 8388608.0))
                                (ash 23 23))
                             #xffffffff)
                   ix))
             (tmp (logand (- ix #x3f330000) #xffffffff))
             (index (% (ash tmp -19) 16))
             (signed-tmp (if (>= tmp #x80000000) (- tmp #x100000000) tmp))
             (exponent (ash signed-tmp -23))
             (iz (logand (- ix (logand tmp #xff800000)) #xffffffff))
             (z (aref (nl-llm-ggml-decode
                       'f32 (nl-llm-quantize--gguf-pack-uint iz 4) 1) 0))
             (invc (aref [1.398907162146528 1.3403141896637998
                          1.286432210124115 1.2367150214269895
                          1.1906977166711752 1.1479821020556429
                          1.1082251448272158 1.0711297413057381
                          1.036437278977283 1.0
                          0.9492859795739057 0.8951049428609004
                          0.8476821620351103 0.8050314851692001
                          0.7664671008843108 0.731428603316328] index))
             (logc (aref [-0.33569133332882284 -0.2929040563774074
                          -0.2518726580937369 -0.21245868807117255
                          -0.17453945183745634 -0.1380057072319758
                          -0.10275976698545139 -0.06871392447020525
                          -0.0357891387398228 0.0
                          0.05204517742929496 0.11081431298787942
                          0.1652495223695143 0.21687389031699977
                          0.2659635028121397 0.3127556664073557] index))
             (r (- (* (float z) invc) 1.0))
             (y0 (+ logc (* (float exponent) 0.6931471805599453)))
             (r2 (* r r))
             (y (+ (* 0.333456765744066 r) -0.4999997485802103)))
        (setq y (+ (* -0.25089342214237154 r2) y))
        (setq y (+ (* y r2) (+ y0 r)))
        (nl-llm-quantize--round-f32 y)))))

(defun nl-llm-quantize-target--matmul-a (a rows cols b cols-b)
  "Float32 matrix product A * B for row-major A and B."
  (let ((result (make-vector (* rows cols-b) 0.0)))
    (dotimes (i rows)
      (let ((a-offset (* i cols)) (result-offset (* i cols-b)))
        (dotimes (l cols)
          (let ((aik (aref a (+ a-offset l))))
            (unless (= aik 0.0)
              (let ((b-offset (* l cols-b)))
                (dotimes (j cols-b)
                  (let ((index (+ result-offset j)))
                    (aset result index
                          (nl-llm-quantize--round-f32
                           (+ (aref result index)
                              (nl-llm-quantize--round-f32
                               (* aik (aref b (+ b-offset j)))))))))))))))
    result))

(defun nl-llm-quantize-target--matmul-at-b (a rows cols-a b cols-b)
  "Float32 matrix product transpose(A) * B for row-major inputs."
  (let ((result (make-vector (* cols-a cols-b) 0.0)))
    (dotimes (i cols-a)
      (let ((result-offset (* i cols-b)))
        (dotimes (l rows)
          (let ((aki (aref a (+ (* l cols-a) i))))
            (unless (= aki 0.0)
              (let ((b-offset (* l cols-b)))
                (dotimes (j cols-b)
                  (let ((index (+ result-offset j)))
                    (aset result index
                          (nl-llm-quantize--round-f32
                           (+ (aref result index)
                              (nl-llm-quantize--round-f32
                               (* aki (aref b (+ b-offset j)))))))))))))))
    result))

(defun nl-llm-quantize-target--mgs-qr (matrix rows columns)
  "Return row-major float32 modified-Gram-Schmidt Q for MATRIX."
  (let ((q (make-vector (* rows columns) 0.0))
        (v (make-vector rows 0.0)))
    (dotimes (j columns)
      (dotimes (i rows)
        (aset v i (aref matrix (+ (* i columns) j))))
      (dotimes (basis j)
        (let ((dot 0.0))
          (dotimes (i rows)
            (setq dot (+ dot (* (aref v i)
                                (aref q (+ (* i columns) basis))))))
          (setq dot (nl-llm-quantize--round-f32 dot))
          (dotimes (i rows)
            (aset v i
                  (nl-llm-quantize--round-f32
                   (- (aref v i)
                      (nl-llm-quantize--round-f32
                       (* dot (aref q (+ (* i columns) basis))))))))))
      (let ((norm-squared 0.0))
        (dotimes (i rows)
          (setq norm-squared (+ norm-squared (* (aref v i) (aref v i)))))
        (let ((norm (nl-llm-quantize-target--f32-sqrt norm-squared)))
          (when (> norm 1.0e-8)
            (let ((inverse (nl-llm-quantize--round-f32 (/ 1.0 norm))))
              (dotimes (i rows)
                (aset q (+ (* i columns) j)
                      (nl-llm-quantize--round-f32 (* (aref v i) inverse)))))))))
    q))

(defun nl-llm-quantize-target--jacobi-diagonalize (matrix dimension &optional trace)
  "Diagonalize symmetric float32 MATRIX in place with b13726 Jacobi sweeps.
When TRACE is a cons cell, add each completed sweep and a matrix copy to its
cdr for differential debugging."
  (let ((epsilon (nl-llm-quantize--round-f32 1.0e-12))
        (f32 #'nl-llm-quantize--round-f32))
    (catch 'jacobi-converged
      (dotimes (sweep 20)
        (let ((converged t))
          (dotimes (p (1- dimension))
            (cl-loop for q from (1+ p) below dimension do
                     (let* ((pp (+ (* p dimension) p))
                            (qq (+ (* q dimension) q))
                            (pq (+ (* p dimension) q))
                            (app (aref matrix pp))
                            (aqq (aref matrix qq))
                            (apq (aref matrix pq)))
                       (when (> (abs apq) epsilon)
                         (setq converged nil)
                         (let* ((tau (funcall f32
                                              (/ (funcall f32 (- aqq app))
                                                 (funcall f32 (* 2.0 apq)))))
                                (tau-squared (funcall f32 (* tau tau)))
                                (root
                                 (nl-llm-quantize-target--f32-sqrt
                                  (funcall f32 (+ 1.0 tau-squared))))
                                (t-value
                                 (if (>= tau 0.0)
                                     (funcall f32 (/ 1.0
                                                     (funcall f32 (+ tau root))))
                                   (funcall f32 (/ -1.0
                                                   (funcall f32 (+ (- tau) root))))))
                                (t-squared (funcall f32 (* t-value t-value)))
                                (c (funcall f32
                                            (/ 1.0
                                               (nl-llm-quantize-target--f32-sqrt
                                                (funcall f32 (+ 1.0 t-squared))))))
                                (s (funcall f32 (* c t-value))))
                           (aset matrix pp
                                 (funcall f32 (- app (funcall f32 (* t-value apq)))))
                           (aset matrix qq
                                 (funcall f32 (+ aqq (funcall f32 (* t-value apq)))))
                           (aset matrix pq 0.0)
                           (aset matrix (+ (* q dimension) p) 0.0)
                           (dotimes (r dimension)
                             (unless (or (= r p) (= r q))
                               (let* ((rp (+ (* r dimension) p))
                                      (rq (+ (* r dimension) q))
                                      (arp (aref matrix rp))
                                      (arq (aref matrix rq))
                                      (new-rp
                                       (funcall f32
                                                (- (funcall f32 (* c arp))
                                                   (funcall f32 (* s arq)))))
                                      (new-rq
                                       (funcall f32
                                                (+ (funcall f32 (* s arp))
                                                   (funcall f32 (* c arq))))))
                                 (aset matrix rp new-rp)
                                 (aset matrix (+ (* p dimension) r) new-rp)
                                 (aset matrix rq new-rq)
                                 (aset matrix (+ (* q dimension) r) new-rq))))
                           (when trace
                             (setcdr trace
                                     (cons (list :rotation sweep p q
                                                 (copy-sequence matrix))
                                           (cdr trace)))))))))
          (when trace
            (setcdr trace (cons (list :sweep sweep (copy-sequence matrix))
                                (cdr trace))))
          (when converged (throw 'jacobi-converged nil)))))
  matrix))

(defun nl-llm-quantize-target--condition-from-eigenvalues (eigenvalues)
  "Return b13726 float32 condition number for sorted EIGENVALUES."
  (if (< (length eigenvalues) 20)
      'infinity
    (let* ((max-sigma
            (nl-llm-quantize-target--f32-sqrt (max 0.0 (aref eigenvalues 0))))
           (min-sigma
            (nl-llm-quantize-target--f32-sqrt
             (max 0.0 (aref eigenvalues 19)))))
      (if (<= min-sigma (nl-llm-quantize--round-f32 1.0e-12))
          'infinity
        (let ((ratio (/ max-sigma min-sigma)))
          (if (> ratio 3.4028234663852886e38)
              'infinity
            (nl-llm-quantize--round-f32 ratio)))))))

(defun nl-llm-quantize-target--normal-f32 (state saved)
  "Return b13726 libstdc++ standard-normal float and update SAVED."
  (if (car saved)
      (prog1 (cdr saved) (setcar saved nil) (setcdr saved nil))
    (let ((x 0.0) (y 0.0) (radius 0.0) (f32 #'nl-llm-quantize--round-f32))
      (while (or (> radius 1.0) (= radius 0.0))
        (setq x (funcall f32 (- (funcall f32
                                         (* 2.0
                                            (funcall f32
                                                     (/ (funcall f32 (float
                                                                      (nl-llm-quantize-target--mt19937-next state)))
                                                        4294967296.0))))
                              1.0))
              y (funcall f32 (- (funcall f32
                                         (* 2.0
                                            (funcall f32
                                                     (/ (funcall f32 (float
                                                                      (nl-llm-quantize-target--mt19937-next state)))
                                                        4294967296.0))))
                              1.0))
              radius (funcall f32
                              (+ (funcall f32 (* x x))
                                 (funcall f32 (* y y))))))
      (let* ((log-radius (nl-llm-quantize-target--f32-log radius))
             (radial (funcall f32
                              (/ (funcall f32 (* -2.0 log-radius)) radius)))
             (multiplier (nl-llm-quantize-target--f32-sqrt radial))
             (result (funcall f32 (* y multiplier))))
        (setcar saved t)
        (setcdr saved (funcall f32 (* x multiplier)))
        result))))

(defun nl-llm-quantize-target--gram-matrix (matrix rows columns)
  "Return symmetric float32 MATRIX * transpose(MATRIX) in row order."
  (let ((gram (make-vector (* rows rows) 0.0)))
    (dotimes (i rows)
      (cl-loop for j from i below rows do
               (let ((sum 0.0))
                 (dotimes (k columns)
                   (setq sum (+ sum
                                (* (aref matrix (+ (* i columns) k))
                                   (aref matrix (+ (* j columns) k))))))
                 (let ((value (nl-llm-quantize--round-f32 sum)))
                   (aset gram (+ (* i rows) j) value)
                   (aset gram (+ (* j rows) i) value)))))
    gram))

(defun nl-llm-quantize-target-estimate-kappa (rows)
  "Estimate sample condition number from float32 ROWS as b13726 does.
Return a finite binary32 condition number or the symbol `infinity' when the
reference estimator cannot resolve its twentieth singular value.  This ports
the HMT randomized SVD with one power iteration, its deterministic float
Gaussian projection, and the exact Jacobi fallback used for small shapes."
  (unless (and (listp rows) rows (vectorp (car rows)) (> (length (car rows)) 0)
               (cl-every (lambda (row)
                           (and (vectorp row) (= (length row) (length (car rows)))
                                (cl-every #'numberp row))) rows))
    (error "Invalid target condition-number sample rows"))
  (let* ((width (length (car rows)))
         (normalized (make-vector (* width (length rows)) 0.0))
         (valid-count 0)
         (f32 #'nl-llm-quantize--round-f32))
    (dolist (row rows)
      (let ((norm-squared 0.0) (finite t))
        (dotimes (column width)
          (let ((value (aref row column)))
            (if (or (not (= value value)) (> (abs value) 3.4028234663852886e38))
                (setq finite nil)
              (setq norm-squared (+ norm-squared (* value value))))))
        (when finite
          (let ((norm (nl-llm-quantize-target--f32-sqrt norm-squared)))
            (when (> norm 1.0e-8)
              (let ((inverse (funcall f32 (/ 1.0 norm)))
                    (offset (* valid-count width)))
                (dotimes (column width)
                  (aset normalized (+ offset column)
                        (funcall f32 (* (aref row column) inverse))))
                (setq valid-count (1+ valid-count))))))))
    (cond
     ((< valid-count 2) 'infinity)
     (t
      (let* ((n width) (m valid-count) (rank 25)
             (direct (>= m rank))
             (transpose (and (not direct) (>= n rank)))
             (seed (logand (+ (* n #x9e3779b97f4a7c15)
                              (* m #xbf58476d1ce4e5b9))
                           #xffffffffffffffff))
             (rng (nl-llm-quantize-target--mt19937 seed))
             (saved (cons nil nil)))
        (cond
         (direct
          (let* ((omega (make-vector (* n rank) 0.0)))
            (dotimes (index (length omega))
              (aset omega index
                    (nl-llm-quantize-target--normal-f32 rng saved)))
            (let* ((y0 (nl-llm-quantize-target--matmul-a
                        normalized m n omega rank))
                   (z (nl-llm-quantize-target--matmul-at-b
                       normalized m n y0 rank))
                   (y1 (nl-llm-quantize-target--matmul-a
                        normalized m n z rank))
                   (q (nl-llm-quantize-target--mgs-qr y1 m rank))
                   (b (nl-llm-quantize-target--matmul-at-b q m rank
                                                          normalized n))
                   (gram (nl-llm-quantize-target--gram-matrix b rank n))
                   (eigenvalues (make-vector rank 0.0)))
              (nl-llm-quantize-target--jacobi-diagonalize gram rank)
              (dotimes (index rank)
                (aset eigenvalues index (aref gram (+ (* index rank) index))))
              (nl-llm-quantize-target--condition-from-eigenvalues
               (sort eigenvalues #'>)))))
         (transpose
          (let* ((omega (make-vector (* m rank) 0.0)))
            (dotimes (index (length omega))
              (aset omega index
                    (nl-llm-quantize-target--normal-f32 rng saved)))
            (let* ((y0 (nl-llm-quantize-target--matmul-at-b
                        normalized m n omega rank))
                   (z (nl-llm-quantize-target--matmul-a
                       normalized m n y0 rank))
                   (y1 (nl-llm-quantize-target--matmul-at-b
                        normalized m n z rank))
                   (q (nl-llm-quantize-target--mgs-qr y1 n rank))
                   (b (make-vector (* rank m) 0.0)))
              (dotimes (j rank)
                (dotimes (k m)
                  (let ((sum 0.0))
                    (dotimes (i n)
                      (setq sum (+ sum
                                   (* (aref q (+ (* i rank) j))
                                      (aref normalized (+ (* k n) i))))))
                    (aset b (+ (* j m) k) (funcall f32 sum)))))
              (let ((gram (nl-llm-quantize-target--gram-matrix b rank m))
                    (eigenvalues (make-vector rank 0.0)))
                (nl-llm-quantize-target--jacobi-diagonalize gram rank)
                (dotimes (index rank)
                  (aset eigenvalues index (aref gram (+ (* index rank) index))))
                (nl-llm-quantize-target--condition-from-eigenvalues
                 (sort eigenvalues #'>))))))
         (t
          (let* ((gram (if (<= m n)
                           (nl-llm-quantize-target--gram-matrix normalized m n)
                         (let ((transposed (make-vector (* n m) 0.0)))
                           (dotimes (i m)
                             (dotimes (j n)
                               (aset transposed (+ (* j m) i)
                                     (aref normalized (+ (* i n) j)))))
                           (nl-llm-quantize-target--gram-matrix transposed n m))))
                 (dimension (if (<= m n) m n))
                 (eigenvalues (make-vector dimension 0.0)))
            (nl-llm-quantize-target--jacobi-diagonalize gram dimension)
            (dotimes (index dimension)
              (aset eigenvalues index (aref gram (+ (* index dimension) index))))
            (nl-llm-quantize-target--condition-from-eigenvalues
             (sort eigenvalues #'>))))))))))

(defun nl-llm-quantize-target--mt19937 (seed)
  "Return a mutable b13726-compatible MT19937 state for integer SEED."
  (let ((state (make-vector 625 0)))
    (aset state 0 (logand seed #xffffffff))
    (dotimes (index 623)
      (let ((previous (aref state index)))
        (aset state (1+ index)
              (logand (+ (* 1812433253
                            (logxor previous (ash previous -30)))
                         (1+ index))
                      #xffffffff))))
    (aset state 624 624)
    state))

(defun nl-llm-quantize-target--mt19937-next (state)
  "Return the next unsigned 32-bit b13726-compatible value from STATE."
  (let ((index (aref state 624)))
    (when (>= index 624)
      (dotimes (position 624)
        (let* ((next (if (= position 623) 0 (1+ position)))
               (mixed (logior (logand (aref state position) #x80000000)
                              (logand (aref state next) #x7fffffff)))
               (twisted (logxor (aref state (mod (+ position 397) 624))
                                (ash mixed -1)
                                (if (= (logand mixed 1) 1) #x9908b0df 0))))
          (aset state position (logand twisted #xffffffff))))
      (setq index 0))
    (let* ((value (aref state index))
           (value (logxor value (ash value -11)))
           (value (logxor value (logand (ash value 7) #x9d2c5680)))
           (value (logxor value (logand (ash value 15) #xefc60000)))
           (value (logxor value (ash value -18))))
      (aset state 624 (1+ index))
      (logand value #xffffffff))))

(defun nl-llm-quantize-target--uniform-offset (state range)
  "Return a libstdc++ uniform integer in [0,RANGE) from MT19937 STATE."
  (unless (> range 0) (error "Invalid target sample offset range"))
  (let ((threshold (% (ash 1 32) range)) (value nil))
    (while (or (null value) (< (logand (* value range) #xffffffff) threshold))
      (setq value (nl-llm-quantize-target--mt19937-next state)))
    (ash (* value range) -32)))

(defun nl-llm-quantize-target-sample-rows
    (tensor-name columns rows slices has-activations)
  "Return b13726 sample count and per-slice source row indices.
TENSOR-NAME, COLUMNS, ROWS, and SLICES describe a two- or three-dimensional
tensor. HAS-ACTIVATIONS selects the larger sampling budget used by b13726.
The result plist contains :rows-per-slice and :indices, one vector per slice.
Sampling ports `sample_count', its DJB2 seed, and libstdc++'s MT19937-backed
`uniform_int_distribution' from b13726 `llama-quant.cpp'."
  (unless (and (stringp tensor-name) (integerp columns) (> columns 0)
               (integerp rows) (> rows 0) (integerp slices) (> slices 0))
    (error "Invalid target row sampling shape"))
  (let* ((scale (min 2.0 (max 0.5 (sqrt (/ (float (max 1 rows)) 4096.0)))))
         (budget (* (if has-activations 1.0 0.5) 1048576.0))
         (slice-budget (/ (* budget scale) slices))
         (minimum (if has-activations 512 256))
         (sample-count
          (max minimum
               (min (floor (+ (/ slice-budget (float columns)) 0.5))
                    (min rows 4096))))
         (sample-count (if (<= rows (* minimum 2)) rows sample-count))
         (hash 5381)
         (bytes (encode-coding-string tensor-name 'utf-8 t))
         (indices nil))
    (dotimes (index (length bytes))
      (setq hash (logand (+ (* hash 33) (aref bytes index))
                         #xffffffffffffffff)))
    (when (= hash 0) (setq hash #xeabada55cafed00d))
    (dotimes (slice slices)
      (let* ((seed (logand (logxor hash #xeabada55cafed00d slice) #xffffffff))
             (state (nl-llm-quantize-target--mt19937 seed))
             (limit (max 1 (min rows sample-count)))
             (stride (/ (float rows) limit))
             (offset (if (> stride 1.0)
                         (nl-llm-quantize-target--uniform-offset
                          state (max 1 (truncate stride)))
                       0))
             (selected nil))
        (dotimes (index limit)
          (let ((row (+ offset (floor (+ (* index stride) 0.5)))))
            (if (>= row rows)
                (setq index limit)
              (push row selected))))
        (push (vconcat (nreverse selected)) indices)))
    (list :rows-per-slice sample-count :indices (nreverse indices))))

(defun nl-llm-quantize-target-quality-score (statistics &optional wce)
  "Return b13726's float32 tensor quality score from STATISTICS.
STATISTICS is a plist with :sum-sq, :h-norm, :l2-dist, :cossim, and :pearson.
When WCE is non-nil, use the angle-sensitive coefficients."
  (unless (and (listp statistics)
               (cl-every (lambda (key) (numberp (plist-get statistics key)))
                         '(:sum-sq :h-norm :l2-dist :cossim :pearson)))
    (error "Invalid target quality statistics"))
  (let* ((f32 #'nl-llm-quantize--round-f32)
         (finite (lambda (value default)
                   (if (and (numberp value)
                            (= value value)
                            (< (abs (float value)) 3.402823466e38))
                       (funcall f32 value)
                     default)))
         (h-norm (funcall finite (plist-get statistics :h-norm) 100.0))
         (h-norm (min 100.0 (max 0.0 h-norm)))
         (concentration (funcall f32 (- 1.0 (funcall f32 (/ h-norm 100.0)))))
         (energy (max 0.0 (funcall finite (plist-get statistics :sum-sq) 0.0)))
         (l2-dist (max 0.0 (funcall finite (plist-get statistics :l2-dist) 0.0)))
         (relative (funcall f32
                            (/ l2-dist
                               (funcall f32 (+ (funcall f32 (sqrt energy))
                                               (funcall f32 1.0e-12))))))
         (density (funcall f32 (/ relative (funcall f32 (+ 1.0 relative)))))
         (corr (lambda (value)
                 (if (funcall finite value nil)
                     (funcall f32
                              (- 1.0
                                 (abs (min 1.0
                                           (max -1.0
                                                (funcall f32 value))))))
                   0.0)))
         (fragility
          (funcall f32
                   (* 0.5
                      (funcall f32
                               (+ (funcall corr (plist-get statistics :cossim))
                                  (funcall corr (plist-get statistics :pearson)))))))
         (concentration-weight (if wce 0.75 0.40))
         (density-weight (if wce 0.15 0.35))
         (fragility-weight (if wce 0.10 0.25)))
    (funcall f32
             (+ (funcall f32
                         (+ (funcall f32
                                    (* (funcall f32 concentration-weight)
                                       concentration))
                            (funcall f32
                                     (* (funcall f32 density-weight) density))))
                (funcall f32 (* (funcall f32 fragility-weight) fragility))))))

(defun nl-llm-quantize--tanh-f32 (value)
  "Return a binary32 approximation of tanh for finite VALUE."
  (let* ((rounded (nl-llm-quantize--round-f32 value))
         (magnitude (abs rounded))
         (exponential (exp (* 2.0 magnitude)))
         (result (/ (- exponential 1.0) (+ exponential 1.0))))
    (nl-llm-quantize--round-f32 (if (< rounded 0.0) (- result) result))))

(defun nl-llm-quantize--integer-bit-length (value)
  "Return the number of significant bits in nonnegative integer VALUE."
  (let ((count 0))
    (while (> value 0)
      (setq count (1+ count)
            value (ash value -1)))
    count))

(defconst nl-llm-quantize--expf-table
  '(#x3ff0000000000000 #x3fefd9b0d3158574 #x3fefb5586cf9890f
    #x3fef9301d0125b51 #x3fef72b83c7d517b #x3fef54873168b9aa
    #x3fef387a6e756238 #x3fef1e9df51fdee1 #x3fef06fe0a31b715
    #x3feef1a7373aa9cb #x3feedea64c123422 #x3feece086061892d
    #x3feebfdad5362a27 #x3feeb42b569d4f82 #x3feeab07dd485429
    #x3feea47eb03a5585 #x3feea09e667f3bcd #x3fee9f75e8ec5f74
    #x3feea11473eb0187 #x3feea589994cce13 #x3feeace5422aa0db
    #x3feeb737b0cdc5e5 #x3feec49182a3f090 #x3feed503b23e255d
    #x3feee89f995ad3ad #x3feeff76f2fb5e47 #x3fef199bdd85529c
    #x3fef3720dcef9069 #x3fef5818dcfba487 #x3fef7c97337b9b5f
    #x3fefa4afa2a490da #x3fefd0765b6e4540)
  "The 32 binary64 table entries used by glibc's single-precision expf.")

(defun nl-llm-quantize--double-from-bits (bits)
  "Decode the positive normal binary64 value represented by BITS."
  (let* ((exponent (logand (ash bits -52) #x7ff))
         (fraction (logand bits #xfffffffffffff)))
    (* (float (+ (ash 1 52) fraction))
       (expt 2.0 (- exponent 1023 52)))))

(defun nl-llm-quantize--exp-f32 (value)
  "Return glibc-compatible binary32 `expf' of finite VALUE.
This follows glibc's 32-entry range-reduction table and cubic polynomial;
its result can differ by one binary32 ULP from correctly rounded `exp'."
  (let* ((x (nl-llm-quantize--round-f32 value))
         (z (* 46.16624130844683 x)) ; 32 / ln(2), binary64 constant
         ;; The 1.5*2^52 trick rounds to an integer using ties-to-even.
         (kd (- (+ z 6755399441055744.0) 6755399441055744.0))
         (ki (truncate kd))
         (r (- z kd))
         (table (nth (logand ki 31) nl-llm-quantize--expf-table))
         (bits (logand (+ table (ash ki 47)) #xffffffffffffffff))
         (s (nl-llm-quantize--double-from-bits bits))
         (c0 1.6938359250920212e-6)
         (c1 0.00023459809789509004)
         (c2 0.021660849396613134)
         (poly-z (+ (* c0 r) c1))
         (r2 (* r r))
         (y (+ (* c2 r) 1.0)))
    (setq y (+ (* poly-z r2) y)
          y (* y s))
    (nl-llm-quantize--round-f32 y)))

(defun nl-llm-quantize--cnif-ordered (items)
  "Return ITEMS sorted by b13726 CNIF score and name order."
  (sort (copy-sequence items)
        (lambda (left right)
          (let ((a (nl-llm-quantize--round-f32 (plist-get left :score)))
                (b (nl-llm-quantize--round-f32 (plist-get right :score))))
            (or (< a b)
                (and (= a b)
                     (string< (plist-get left :name)
                              (plist-get right :name))))))))

(defun nl-llm-quantize--cnif-median (sorted)
  "Return the b13726 binary32 median of sorted score ITEMS."
  (let* ((count (length sorted))
         (middle (/ count 2))
         (left (nl-llm-quantize--round-f32
                (plist-get (nth (1- middle) sorted) :score)))
         (right (nl-llm-quantize--round-f32
                 (plist-get (nth middle sorted) :score))))
    (if (= (% count 2) 1)
        right
      (nl-llm-quantize--round-f32
       (* (nl-llm-quantize--round-f32 0.5)
          (nl-llm-quantize--round-f32 (+ left right)))))))

(defun nl-llm-quantize--cnif-rank (items beta result)
  "Rank ITEMS into RESULT with b13726's float32 rank scaling."
  (let* ((sorted (nl-llm-quantize--cnif-ordered items))
         (count (length sorted))
         (index 0)
         (f32 #'nl-llm-quantize--round-f32)
         (beta (funcall f32 beta)))
    (if (= count 1)
        (puthash (plist-get (car sorted) :name) 1.0 result)
      (while (< index count)
        (let ((next (1+ index))
              (score (funcall f32 (plist-get (nth index sorted) :score))))
          (while (and (< next count)
                      (<= (abs (- (funcall f32
                                          (plist-get (nth next sorted) :score))
                                  score))
                          (funcall f32 1.0e-6)))
            (setq next (1+ next)))
          (let* ((position
                  (funcall f32
                           (/ (funcall f32
                                       (* (funcall f32 0.5)
                                          (funcall f32 (+ index next -1))))
                              (funcall f32 (1- count)))))
                 (scale
                  (funcall f32
                           (exp (funcall f32
                                         (* beta
                                            (funcall f32
                                                     (- (funcall f32
                                                                 (* 2.0 position))
                                                        1.0))))))))
            (cl-loop for at from index below next do
                     (puthash (plist-get (nth at sorted) :name) scale result)))
          (setq index next))))))

(defun nl-llm-quantize--cnif-pool (items beta result)
  "Normalize one b13726 CNIF score pool ITEMS into RESULT."
  (let ((f32 #'nl-llm-quantize--round-f32))
    (if (< (length items) 8)
        (nl-llm-quantize--cnif-rank items beta result)
      (let* ((sorted (nl-llm-quantize--cnif-ordered items))
             (center (nl-llm-quantize--cnif-median sorted))
             (deviations
              (sort (mapcar
                     (lambda (item)
                       (funcall f32
                                (abs (- (funcall f32
                                                (plist-get item :score))
                                        center))))
                     sorted) #'<))
             (deviation-items
              (mapcar (lambda (value) (list :score value)) deviations))
             (mad (nl-llm-quantize--cnif-median deviation-items)))
        (if (<= mad (funcall f32 1.0e-6))
            (nl-llm-quantize--cnif-rank items beta result)
          (let ((inverse
                 (funcall f32
                          (/ 1.0
                             (funcall f32
                                      (+ (funcall f32
                                                  (* (funcall f32 1.4826) mad))
                                         (funcall f32 1.0e-6)))))))
            (dolist (item sorted)
              (let* ((delta (funcall f32
                                     (- (funcall f32
                                                 (plist-get item :score))
                                        center)))
                     (z (min 4.0 (max -4.0
                                     (funcall f32 (* delta inverse)))))
                     (scaled (funcall f32
                                      (* (funcall f32 beta)
                                         (nl-llm-quantize--tanh-f32
                                          (funcall f32
                                                   (* (funcall f32 0.8) z))))))
                     (factor (nl-llm-quantize--exp-f32 scaled)))
                (puthash (plist-get item :name) factor result)))))))))

(defun nl-llm-quantize-target-cnif-scales (scores)
  "Return b13726 CNIF multipliers for tensor SCORES.
Each item is a plist with unique string :name, binary32 :score, and optional
:wce. MSE and WCE score pools are normalized separately."
  (unless (and (listp scores)
               (cl-every (lambda (item)
                           (and (stringp (plist-get item :name))
                                (numberp (plist-get item :score))))
                         scores))
    (error "Invalid target CNIF scores"))
  (let ((result (make-hash-table :test 'equal)))
    (nl-llm-quantize--cnif-pool
     (cl-remove-if (lambda (item) (plist-get item :wce)) scores) 0.40 result)
    (nl-llm-quantize--cnif-pool
     (cl-remove-if-not (lambda (item) (plist-get item :wce)) scores) 0.25 result)
    (mapcar (lambda (item)
              (cons (plist-get item :name)
                    (gethash (plist-get item :name) result 1.0)))
            scores)))

(defconst nl-llm-quantize--target-bpw-ftypes
  '((1.5625 . "IQ1_S") (1.75 . "IQ1_M") (2.0625 . "IQ2_XXS")
    (2.3125 . "IQ2_XS") (2.5625 . "IQ2_S") (2.625 . "Q2_K")
    (3.0625 . "IQ3_XXS") (3.4375 . "Q3_K") (4.25 . "IQ4_XS")
    (4.5 . "Q4_K") (5.5 . "Q5_K") (6.5625 . "Q6_K")
    (8.5 . "Q8_0") (16.0 . "F16"))
  "b13726 `get_ftype' threshold map for --target-bpw.")

(defun nl-llm-quantize-ftype-for-target-bpw (bpw)
  "Return the b13726 ftype plist selected for numeric target BPW.
BPW is rounded to binary32 and selects the first `get_ftype' threshold at
least as large as that value."
  (unless (numberp bpw) (error "Target BPW must be numeric"))
  (let ((value (nl-llm-quantize--round-f32 (float bpw))))
    (unless (and (<= 0.0 value) (<= value 16.0))
      (error "Invalid target BPW %S" bpw))
    (let ((name (cl-loop for (threshold . ftype) in nl-llm-quantize--target-bpw-ftypes
                         when (<= value threshold) return ftype)))
      (unless name (error "No ftype for target BPW %S" bpw))
      (nl-llm-quantize-parse-ftype name))))

(defun nl-llm-quantize-parse-ftype (text)
  "Parse a b13726 llama-quantize FTYPE name or integer ID.
Return a plist with :name, :id, and :base-type.  Mix adjustments require
model tensor metadata and are handled by the quantize selection pass."
  (unless (stringp text) (error "Quantization type must be a string"))
  (let* ((upper (upcase text))
         (option (or (cl-loop for entry in nl-llm-quantize--ftypes
                              when (string= upper (car entry)) return entry)
                     (when (string-match-p "\\`[0-9]+\\'" text)
                       (let ((id (string-to-number text)))
                         (cl-loop for entry in nl-llm-quantize--ftypes
                                  when (= id (cadr entry)) return entry))))))
    (unless option (error "Invalid quantization ftype %S" text))
    (list :name (car option) :id (cadr option) :base-type (caddr option))))

(defconst nl-llm-quantize--fallback-types
  '((iq1_s . iq4_nl) (iq1_m . iq4_nl) (iq2_xxs . iq4_nl)
    (iq2_xs . iq4_nl) (iq2_s . iq4_nl) (iq3_xxs . iq4_nl)
    (iq3_s . iq4_nl) (iq4_xs . iq4_nl)
    (q2_0 . q4_0) (q2_K . q4_0) (q3_K . q4_0)
    (tq1_0 . q4_0) (tq2_0 . q4_0) (ptq1_0 . q4_0)
    (q4_K . q5_0) (q5_K . q5_1) (q6_K . q8_0))
  "b13726 llama-quant.cpp fallback_type_for map.")

(defun nl-llm-quantize-fallback-type-for (type)
  "Return b13726 fallback GGML TYPE, or nil when it has no smaller fallback.
Signal an error for types wider than 32 elements without a defined fallback."
  (let* ((descriptor (nl-llm-ggml-type type))
         (name (plist-get descriptor :name))
         (entry (assoc (intern name) nl-llm-quantize--fallback-types))
         (block (plist-get descriptor :block)))
    (cond (entry (cdr entry))
          ((<= block 32) nil)
          (t (error "No tensor type fallback is defined for %s" name)))))

(defun nl-llm-quantize-compatible-type-for (type columns)
  "Return b13726 compatible type for TYPE and tensor first dimension COLUMNS."
  (unless (and (integerp columns) (>= columns 0))
    (error "Tensor column count must be a nonnegative integer"))
  (let ((block (plist-get (nl-llm-ggml-type type) :block)))
    (if (or (<= block 1) (= (% columns block) 0))
        type
      (let ((fallback (nl-llm-quantize-fallback-type-for type)))
        (if (and fallback
                 (let ((fallback-block
                        (plist-get (nl-llm-ggml-type fallback) :block)))
                   (or (<= fallback-block 1) (= (% columns fallback-block) 0))))
            fallback
          'f16)))))

(defun nl-llm-quantize-use-more-bits-p (layer layer-count)
  "Return whether b13726's automatic mixes use more bits at LAYER.
LAYER and LAYER-COUNT are nonnegative integers.  The first and last eighths
are selected, along with every third position (offset two) in the middle."
  (unless (and (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0))
    (error "Layer and layer count must be nonnegative integers"))
  (let ((first (/ layer-count 8))
        (last (/ (* 7 layer-count) 8)))
    (or (< layer first)
        (>= layer last)
        (= (% (- layer first) 3) 2))))

(defconst nl-llm-quantize--tensor-categories
  '(token_embd attention_q attention_v attention_k attention_qkv attention_kv_b
    attention_output attention_gate ffn_up ffn_gate ffn_down ffn_latent output
    other)
  "b13726 `tensor_category' enum names in declaration order.")

(defun nl-llm-quantize-tensor-category (tensor-name)
  "Return b13726's broad category for TENSOR-NAME.
Matching is case-sensitive and follows `tensor_get_category' precedence."
  (unless (stringp tensor-name) (error "Tensor name must be a string"))
  (let ((case-fold-search nil))
    (cond
     ((member tensor-name '("output.weight")) 'output)
     ((member tensor-name '("token_embd.weight" "per_layer_token_embd.weight"))
      'token_embd)
     ((or (string-match-p (regexp-quote "attn_qkv.weight") tensor-name)
          (string-match-p (regexp-quote "attn_qkv_gate.weight") tensor-name))
      'attention_qkv)
     ((string-match-p (regexp-quote "attn_kv_b.weight") tensor-name) 'attention_kv_b)
     ((string-match-p (regexp-quote "attn_v.weight") tensor-name) 'attention_v)
     ((string-match-p (regexp-quote "attn_k.weight") tensor-name) 'attention_k)
     ((string-match-p (regexp-quote "attn_q.weight") tensor-name) 'attention_q)
     ((string-match-p (regexp-quote "attn_output.weight") tensor-name) 'attention_output)
     ((string-match-p (regexp-quote "ffn_up") tensor-name) 'ffn_up)
     ((string-match-p (regexp-quote "ffn_gate") tensor-name) 'ffn_gate)
     ((string-match-p (regexp-quote "ffn_latent") tensor-name) 'ffn_latent)
     ((string-match-p (regexp-quote "attn_gate.weight") tensor-name) 'attention_gate)
     ((string-match-p (regexp-quote "ffn_down") tensor-name) 'ffn_down)
     (t 'other))))

(defun nl-llm-quantize--name-contains-any-p (name substrings)
  "Return non-nil when NAME contains any case-sensitive SUBSTRINGS."
  (let ((case-fold-search nil))
    (cl-some (lambda (part) (string-match-p (regexp-quote part) name)) substrings)))

(defun nl-llm-quantize-tensor-allows-quantization
    (tensor-name dimensions architecture only-copy quantize-output
                 &optional position-embedding-name token-types-name)
  "Return b13726 tensor_allows_quantization for one tensor.
TENSOR-NAME, DIMENSIONS, ARCHITECTURE, ONLY-COPY, and QUANTIZE-OUTPUT map to
the corresponding llama parameters. The two optional names are the
architecture-resolved POS_EMBD and TOKEN_TYPES names used by `LLM_TN'."
  (unless (and (stringp tensor-name) (integerp dimensions) (>= dimensions 0)
               (or (symbolp architecture) (stringp architecture))
               (or (null position-embedding-name) (stringp position-embedding-name))
               (or (null token-types-name) (stringp token-types-name)))
    (error "Invalid tensor quantization eligibility arguments"))
  (let* ((arch (downcase (if (symbolp architecture)
                             (symbol-name architecture) architecture)))
         (quantize (and (not only-copy) (>= dimensions 2)
                        (string-suffix-p "weight" tensor-name)
                        (not (nl-llm-quantize--name-contains-any-p
                              tensor-name
                              '("_norm.weight" "ffn_gate_inp.weight"
                                "ffn_gate_tid2eid.weight" "engram_gate.weight"
                                "altup" "laurel" "per_layer_model_proj"
                                "ssm_conv1d" "shortconv.conv.weight"
                                "attn_rel_b.weight" ".position_embd" "sam.pos_embd"
                                "sam.neck." "sam.net_" ".rel_pos" ".patch_embd"
                                ".patch_merger" "a.rvq.codebook" "mm.a.code_embd"
                                "time_mix_first.weight" "time_mix_w0.weight" "time_mix_w1.weight"
                                "time_mix_w2.weight" "time_mix_v0.weight" "time_mix_v1.weight"
                                "time_mix_v2.weight" "time_mix_a0.weight" "time_mix_a1.weight"
                                "time_mix_a2.weight" "time_mix_g1.weight" "time_mix_g2.weight"
                                "time_mix_decay_w1.weight" "time_mix_decay_w2.weight"
                                "time_mix_lerp_fused.weight" "conv2d_spatial.weight" "conv_dw"
                                "indexer.k_proj.weight" "indexer.q_proj.weight"
                                "indexer.k_proj.weight" "indexer.q_proj.weight"))))))
    (when (and quantize (not quantize-output) (string= tensor-name "output.weight"))
      (setq quantize nil))
    (when (and quantize
               (or (and position-embedding-name
                        (string= tensor-name position-embedding-name))
                   (and token-types-name (string= tensor-name token-types-name))))
      (setq quantize nil))
    (when (and quantize
               (member arch '("hy_v4_flash")))
      (when (nl-llm-quantize--name-contains-any-p
             tensor-name '("engram_kv_b.weight" "engram_hc_scale.weight"
                           "indexer_compressor_ape.weight"))
        (setq quantize nil)))
    (when (and quantize (member arch '("limite")))
      (when (nl-llm-quantize--name-contains-any-p
             tensor-name '("attn_gate.weight" "attn_ve_gate.weight" "mudd_"))
        (setq quantize nil)))
    (when (and quantize (string= arch "glm_loop")
               (string-prefix-p "loop_gate_" tensor-name))
      (setq quantize nil))
    (when (and quantize (member arch '("inkling2" "inkling2_loop"))
               (nl-llm-quantize--name-contains-any-p
                tensor-name '("_conv.weight" "_clip.weight" "_res_query.weight"
                              "attn_rel_bias.weight" ".loop_")))
      (setq quantize nil))
    (when (and quantize (string= arch "quark")
               (string-match-p (regexp-quote "attn_value_res_") tensor-name))
      (setq quantize nil))
    (when (and quantize (string= arch "zaya1")
               (nl-llm-quantize--name-contains-any-p tensor-name '("ffn_router_" "cca_conv_grp")))
      (setq quantize nil))
    (when (and quantize
               (or (string-prefix-p "a.conv1d." tensor-name)
                   (string-prefix-p "a.gen.wav.quant." tensor-name)))
      (setq quantize nil))
    (when (and quantize (string= arch "metis16")
               (or (string-prefix-p "depth_mem_" tensor-name)
                   (string-prefix-p "cont_" tensor-name)
                   (nl-llm-quantize--name-contains-any-p
                    tensor-name '("stream_embd" "attn_pass_lora" "ffn_exp_embd" "hc_"))))
      (setq quantize nil))
    (when (and quantize (string= arch "kimi_k31")
               (nl-llm-quantize--name-contains-any-p
                tensor-name '("indexer.attn_q_b" "indexer.attn_k" "indexer.proj")))
      (setq quantize nil))
    (when (and quantize (string= arch "glm5_next")
               (nl-llm-quantize--name-contains-any-p
                tensor-name '("hc_" "indexer.attn_q_b" "indexer.attn_k" "indexer.proj"
                              "indexer_compressor_gate" "indexer_compressor_ape"
                              "ssm_f_a.weight" "ssm_f_b.weight" "ssm_g_a.weight"
                              "ssm_g_b.weight" "ssm_beta.weight" "attn_kv_a_mqa.weight"
                              "attn_k_b.weight" "attn_v_b.weight")))
      (setq quantize nil))
    (when (and quantize (string= arch "xing4_0")
               (string-match-p (regexp-quote "hc_") tensor-name))
      (setq quantize nil))
    (when (and quantize (string= arch "raon1_mini")
               (nl-llm-quantize--name-contains-any-p
                tensor-name '("hc_" "ssm_f_a.weight" "ssm_f_b.weight"
                              "ssm_beta.weight" "ssm_rda.weight")))
      (setq quantize nil))
    (when (and quantize (string= arch "vllm_decision2")
               (string-prefix-p "decision." tensor-name))
      (setq quantize nil))
    quantize))

(defun nl-llm-quantize-tensor-expert-p (tensor-name)
  "Return non-nil if b13726 treats TENSOR-NAME as an expert tensor."
  (unless (stringp tensor-name) (error "Tensor name must be a string"))
  (let ((case-fold-search nil))
    (or (string-match-p (regexp-quote "_exps.") tensor-name)
        (string-match-p (regexp-quote "_chexps.") tensor-name))))

(defun nl-llm-quantize-attention-v-category-p (category)
  "Return whether b13726 treats CATEGORY as attention-v-like."
  (memq category '(attention_v attention_qkv attention_kv_b)))

(defun nl-llm-quantize-layer-info (layer layer-count expert-count tensor-name)
  "Return b13726's `(LAYER . LAYER-COUNT)' for TENSOR-NAME.
For models with multiple experts, parse the `blk.N.' prefix; decision head
`dec.blk.N.' names use their own layer number without range validation."
  (unless (and (integerp layer) (integerp layer-count)
               (integerp expert-count) (stringp tensor-name))
    (error "Invalid layer information arguments"))
  (if (<= expert-count 1)
      (cons layer layer-count)
    (let ((case-fold-search nil))
      (cond
       ((string-match "\\`blk\\.\\s-*\\([+-]?[0-9]+\\)" tensor-name)
        (let ((parsed (string-to-number (match-string 1 tensor-name))))
          (unless (and (>= parsed 0) (< parsed layer-count))
            (error "Bad layer %d for tensor %s. Must be in [0, %d)"
                   parsed tensor-name layer-count))
          (cons parsed layer-count)))
       ((string-match "\\`dec\\.blk\\.\\s-*\\([+-]?[0-9]+\\)" tensor-name)
        (cons (string-to-number (match-string 1 tensor-name)) layer-count))
       (t (error "Failed to determine layer for tensor %s" tensor-name))))))

(defun nl-llm-quantize-unused-kv-p (tensor-name unused-from)
  "Return whether TENSOR-NAME is an unused K/V tensor at or after UNUSED-FROM.
This matches b13726 `tensor_name_match_unused_kv' exactly."
  (unless (and (stringp tensor-name) (integerp unused-from))
    (error "Invalid unused K/V arguments"))
  (and (>= unused-from 0)
       (let ((case-fold-search nil))
         (and (string-match
               "\\`blk\\.\\([0-9]+\\)\\.attn_[kv]\\.weight\\'" tensor-name)
              (>= (string-to-number (match-string 1 tensor-name)) unused-from)))))

(defun nl-llm-quantize-q4-k-m-layer-adjustment
    (category layer layer-count &optional falcon expert-count)
  "Return b13726 Q4_K_M layer adjustment for CATEGORY.
For attention-v-like categories, selected `use_more_bits' positions become
`q6_K'. FFN-down positions become `q6_K' at selected positions; Falcon uses
`q6_K' in its first sixteenth and `q5_K' at the remaining selected positions.
The default result is `q4_K'."
  (unless (and (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0))
    (error "Invalid Q4_K_M layer adjustment arguments"))
  (cond
   ((and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8)) 'q8_0)
   ((and (eq category 'attention_k) (eql expert-count 8)) 'q8_0)
   ((nl-llm-quantize-attention-v-category-p category)
    (if (nl-llm-quantize-use-more-bits-p layer layer-count) 'q6_K 'q4_K))
   ((eq category 'ffn_down)
    (cond
     ((and falcon (< layer (/ layer-count 16))) 'q6_K)
     ((nl-llm-quantize-use-more-bits-p layer layer-count)
      (if falcon 'q5_K 'q6_K))
     (t 'q4_K)))
   (t 'q4_K)))

(defun nl-llm-quantize-q4-k-m-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 Q4_K_M using CONTEXT.
CONTEXT may contain :attention-index and :attention-count for attention-v
categories, :ffn-down-index and :ffn-down-count for FFN-down, plus :falcon
and :expert-count. The resolver callback applies the corresponding counter
and layer rule to each tensor category."
  (let ((falcon (plist-get context :falcon))
        (experts (or (plist-get context :expert-count) 1))
        (attention-index (or (plist-get context :attention-index) 0))
        (attention-count (or (plist-get context :attention-count) 0))
        (down-index (or (plist-get context :ffn-down-index) 0))
        (down-count (or (plist-get context :ffn-down-count) 0)))
    (lambda (_default _tensor-name category)
      (if (nl-llm-quantize-attention-v-category-p category)
          (nl-llm-quantize-q4-k-m-layer-adjustment
           category attention-index attention-count falcon experts)
        (nl-llm-quantize-q4-k-m-layer-adjustment
         category down-index down-count falcon experts)))))

(defun nl-llm-quantize-q5-k-m-layer-adjustment (category layer layer-count &optional expert-count)
  "Return b13726 Q5_K_M layer adjustment for CATEGORY.
Selected attention-v-like and FFN-down layers become `q6_K'; other layers
retain `q5_K'."
  (unless (and (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0))
    (error "Invalid Q5_K_M layer adjustment arguments"))
  (cond
   ((and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8)) 'q8_0)
   ((and (eq category 'attention_k) (eql expert-count 8)) 'q8_0)
   ((and (or (nl-llm-quantize-attention-v-category-p category)
               (eq category 'ffn_down))
          (nl-llm-quantize-use-more-bits-p layer layer-count))
    'q6_K)
   (t 'q5_K)))

(defun nl-llm-quantize-q5-k-m-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 Q5_K_M using CONTEXT.
CONTEXT may contain :attention-index and :attention-count for attention-v
categories, :ffn-down-index and :ffn-down-count for FFN-down, and
:expert-count. The callback applies the appropriate mix counter per category."
  (let ((experts (or (plist-get context :expert-count) 1))
        (attention-index (or (plist-get context :attention-index) 0))
        (attention-count (or (plist-get context :attention-count) 0))
        (down-index (or (plist-get context :ffn-down-index) 0))
        (down-count (or (plist-get context :ffn-down-count) 0)))
    (lambda (_default _tensor-name category)
      (if (nl-llm-quantize-attention-v-category-p category)
          (nl-llm-quantize-q5-k-m-layer-adjustment
           category attention-index attention-count experts)
        (nl-llm-quantize-q5-k-m-layer-adjustment
         category down-index down-count experts)))))

(defun nl-llm-quantize-q4-k-s-layer-adjustment
    (category layer layer-count &optional falcon expert-count)
  "Return b13726 Q4_K_S layer adjustment for CATEGORY.
The first four attention-v-like entries become `q5_K'. FFN-down entries in
the first eighth become `q5_K' except on Falcon; all others remain `q4_K'."
  (unless (and (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0))
    (error "Invalid Q4_K_S layer adjustment arguments"))
  (cond
   ((and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8)) 'q8_0)
   ((and (eq category 'attention_k) (eql expert-count 8)) 'q8_0)
   ((and (nl-llm-quantize-attention-v-category-p category) (< layer 4)) 'q5_K)
   ((and (eq category 'ffn_down) (not falcon) (< layer (/ layer-count 8))) 'q5_K)
   (t 'q4_K)))

(defun nl-llm-quantize-q4-k-s-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 Q4_K_S using CONTEXT.
CONTEXT may contain :attention-index and :attention-count for attention-v
categories, :ffn-down-index and :ffn-down-count for FFN-down, :falcon, and
:expert-count. The callback applies the appropriate index per category."
  (let ((falcon (plist-get context :falcon))
        (experts (or (plist-get context :expert-count) 1))
        (attention-index (or (plist-get context :attention-index) 0))
        (attention-count (or (plist-get context :attention-count) 0))
        (down-index (or (plist-get context :ffn-down-index) 0))
        (down-count (or (plist-get context :ffn-down-count) 0)))
    (lambda (_default _tensor-name category)
      (if (nl-llm-quantize-attention-v-category-p category)
          (nl-llm-quantize-q4-k-s-layer-adjustment
           category attention-index attention-count falcon experts)
        (nl-llm-quantize-q4-k-s-layer-adjustment
         category down-index down-count falcon experts)))))

(defun nl-llm-quantize-iq1-iq2-mix-adjustment
    (type category gqa-count expert-count ffn-down-index ffn-down-count)
  "Return b13726 IQ1/IQ2 low-bit mix adjustment for one tensor.
TYPE is one of `iq2_xxs', `iq2_xs', `iq1_s', `iq2_s', `iq2_m', or `iq1_m'.
GQA-COUNT, EXPERT-COUNT, FFN-DOWN-INDEX, and FFN-DOWN-COUNT provide the
model and ordered FFN-down context used by `llama-quant.cpp'."
  (unless (and (memq type '(iq2_xxs iq2_xs iq1_s iq2_s iq2_m iq1_m))
               (memq category nl-llm-quantize--tensor-categories)
               (integerp gqa-count) (>= gqa-count 0)
               (integerp expert-count) (>= expert-count 0)
               (integerp ffn-down-index) (>= ffn-down-index 0)
               (integerp ffn-down-count) (>= ffn-down-count 0))
    (error "Invalid IQ1/IQ2 mix adjustment arguments"))
  (cond
   ((eq category 'token_embd)
    (if (memq type '(iq2_s iq2_m)) 'iq3_s 'q2_K))
   ((nl-llm-quantize-attention-v-category-p category)
    (cond ((or (>= gqa-count 4) (>= expert-count 4)) 'q4_K)
          ((memq type '(iq2_s iq2_m)) 'iq3_s)
          (t 'q2_K)))
   ((and (eq category 'attention_k) (= expert-count 8)) 'q4_K)
   ((eq category 'ffn_down)
    (if (< ffn-down-index (/ ffn-down-count 8))
        (if (memq type '(iq2_s iq2_m)) 'iq3_s 'q2_K)
      type))
   ((eq category 'attention_output)
    (cond ((= expert-count 8) 'q5_K)
          ((memq type '(iq1_s iq1_m)) 'iq2_xxs)
          ((memq type '(iq2_s iq2_m)) 'iq3_s)
          (t type)))
   (t type)))

(defun nl-llm-quantize-iq1-iq2-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 low-bit IQ mixes.
CONTEXT may contain :type, :gqa-count, :expert-count, :ffn-down-index, and
:ffn-down-count. :type carries the llama.cpp ftype when it has no GGML type."
  (let ((type (plist-get context :type))
        (gqa (or (plist-get context :gqa-count) 0))
        (experts (or (plist-get context :expert-count) 0))
        (down-index (or (plist-get context :ffn-down-index) 0))
        (down-count (or (plist-get context :ffn-down-count) 0)))
    (lambda (default _tensor-name category)
      (let ((adjusted
             (nl-llm-quantize-iq1-iq2-mix-adjustment
              (or type default) category gqa experts down-index down-count)))
        (if (and type (eq adjusted type) (not (eq type default)))
            default
          adjusted)))))

(defun nl-llm-quantize-token-embedding-adjustment (type ftype &optional token-type)
  "Return b13726 token-embedding type for candidate TYPE and FTYPE.
When TOKEN-TYPE is a valid GGML enum type it overrides the default mix.
Otherwise apply llama.cpp's token embedding rules for low-bit ftypes."
  (unless (and (nl-llm-ggml-type type)
               (or (symbolp ftype) (stringp ftype))
               (or (null token-type) (nl-llm-ggml-type token-type)))
    (error "Invalid token embedding adjustment arguments"))
  (let ((mode (downcase (if (symbolp ftype) (symbol-name ftype) ftype)))
        (pin (and token-type
                  (intern (plist-get (nl-llm-ggml-type token-type) :name)))))
    (or pin
        (cond
         ((member mode '("iq2_xxs" "iq2_xs" "iq1_s" "iq1_m")) 'q2_K)
         ((member mode '("iq2_s" "iq2_m" "iq3_xxs")) 'iq3_s)
         ((member mode '("tq1_0" "tq2_0" "q2_0" "ptq1_0")) 'q4_K)
         (t type)))))

(defun nl-llm-quantize-output-tensor-adjustment
    (type ftype architecture &optional columns)
  "Return b13726's automatic type for an OUTPUT tensor.
TYPE is the ftype default; COLUMNS is `tensor->ne[0]' when known.
This applies only when there is no explicit output-type pin.
ARCHITECTURE accepts a symbol or string such as `falcon'."
  (unless (and (nl-llm-ggml-type type)
               (or (symbolp ftype) (stringp ftype))
               (or (symbolp architecture) (stringp architecture) (null architecture))
               (or (null columns) (and (integerp columns) (>= columns 0))))
    (error "Invalid output tensor adjustment arguments"))
  (let* ((mode (downcase (if (symbolp ftype) (symbol-name ftype) ftype)))
         (arch (downcase (if (symbolp architecture)
                             (symbol-name architecture)
                           (or architecture ""))))
         (descriptor (nl-llm-ggml-type type))
         (type-name (intern (plist-get descriptor :name)))
         (block (plist-get descriptor :block)))
    (cond
     ((string= mode "mxfp4_moe") 'q8_0)
     ((or (string= arch "falcon")
          (and columns (> block 1) (/= (% columns block) 0)))
      'q8_0)
     ((member mode '("iq2_xxs" "iq2_xs" "iq3_xxs" "iq1_s" "iq2_s"
                     "iq2_m" "iq1_m"))
      'q5_K)
     ((eq type-name 'q8_0) 'q8_0)
     (t 'q6_K))))

(defun nl-llm-quantize-mxfp4-moe-adjustment (type ftype tensor-name)
  "Return b13726 MXFP4_MOE mix type for TENSOR-NAME.
Expert tensors use `mxfp4'; other tensors use `q8_0'. Preserve TYPE for
other FTYPE values."
  (unless (and (nl-llm-ggml-type type)
               (or (symbolp ftype) (stringp ftype))
               (stringp tensor-name))
    (error "Invalid MXFP4_MOE adjustment arguments"))
  (if (string= (downcase (if (symbolp ftype) (symbol-name ftype) ftype))
               "mxfp4_moe")
      (if (nl-llm-quantize-tensor-expert-p tensor-name) 'mxfp4 'q8_0)
    type))

(defun nl-llm-quantize-mxfp4-moe-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 MXFP4_MOE using CONTEXT.
CONTEXT may contain :ftype. The callback receives the tensor name and uses
the resolver's default type for expert and non-expert tensor rules."
  (let ((ftype (or (plist-get context :ftype) 'mxfp4_moe)))
    (lambda (default tensor-name _category)
      (nl-llm-quantize-mxfp4-moe-adjustment default ftype tensor-name))))

(defvar nl-llm-quantize--quantized-types)

(defun nl-llm-quantize-raon1-mini-floor-adjustment
    (type ftype category tensor-name &optional architecture)
  "Return b13726 RAON1 Mini quantization floor for one tensor.
TYPE is the candidate GGML type; FTYPE is the original llama quantization
mode, CATEGORY is its tensor category, and TENSOR-NAME is the exact name.
ARCHITECTURE defaults to `raon1_mini'."
  (unless (and (stringp tensor-name)
               (memq category nl-llm-quantize--tensor-categories)
               (or (symbolp ftype) (stringp ftype))
               (or (null architecture) (symbolp architecture) (stringp architecture)))
    (error "Invalid RAON1 Mini floor arguments"))
  (let* ((info (nl-llm-ggml-type type))
         (candidate (intern (plist-get info :name)))
         (mode (downcase (if (symbolp ftype) (symbol-name ftype) ftype)))
         (arch (downcase (if (symbolp (or architecture 'raon1_mini))
                             (symbol-name (or architecture 'raon1_mini))
                           (or architecture 'raon1_mini))))
         (floor nil))
    (when (and (string= arch "raon1_mini")
               (memq candidate nl-llm-quantize--quantized-types))
      (let* ((k-4-5 (member mode '("q4_k_s" "q4_k_m" "q5_k_s" "q5_k_m")))
             (low (member mode '("iq4_xs" "iq4_nl" "q3_k_s" "q3_k_m" "q3_k_l"
                                 "iq3_xxs" "iq3_xs" "iq3_s" "iq3_m" "q2_k"
                                 "q2_k_s" "iq2_xxs" "iq2_xs" "iq2_s" "iq2_m"
                                 "iq1_s" "iq1_m")))
             (raised-name
              (let ((case-fold-search nil))
                (cl-some (lambda (part) (string-match-p (regexp-quote part) tensor-name))
                         '("attn_q_a.weight" "attn_q_b.weight" "attn_k_b.weight"
                           "attn_kv_a_mqa.weight" "attn_v_b.weight" "_shexp.weight"))))
             (ssm-name
              (let ((case-fold-search nil))
                (string-match-p (regexp-quote "ssm_g.weight") tensor-name))))
        (cond
         ((memq category '(attention_output attention_gate))
          (setq floor (cond (k-4-5 'q8_0) (low 'q6_K))))
         (raised-name
          (when (or k-4-5 low) (setq floor 'q6_K)))
         ((or ssm-name (memq category '(attention_q attention_k attention_v)))
          (when k-4-5 (setq floor 'q6_K))))
        (when (and floor
                   (< (* 8.0 (/ (plist-get info :bytes) (float (plist-get info :block))))
                      (* 8.0 (/ (plist-get (nl-llm-ggml-type floor) :bytes)
                                (float (plist-get (nl-llm-ggml-type floor) :block))))))
          (setq candidate floor))))
    candidate))

(defun nl-llm-quantize-raon1-mini-floor-mix-function (ftype context)
  "Return a resolver MIX-FUNCTION for the b13726 RAON1 Mini floor.
CONTEXT may contain :architecture; it defaults to `raon1_mini'."
  (let ((architecture (or (plist-get context :architecture) 'raon1_mini)))
    (lambda (default tensor-name category)
      (nl-llm-quantize-raon1-mini-floor-adjustment
       default ftype category tensor-name architecture))))

(defun nl-llm-quantize-attention-output-adjustment (type ftype falcon expert-count)
  "Return b13726 attention-output adjustment for candidate TYPE.
FTYPE is the original llama quantization mode; FALCON selects its architecture
branch and EXPERT-COUNT controls the eight-expert override."
  (unless (and (nl-llm-ggml-type type)
               (or (symbolp ftype) (stringp ftype))
               (integerp expert-count) (>= expert-count 0))
    (error "Invalid attention-output adjustment arguments"))
  (let ((mode (downcase (if (symbolp ftype) (symbol-name ftype) ftype))))
    (cond
     ((and (not falcon) (= expert-count 8)
           (member mode '("q2_k" "iq3_xs" "iq3_xxs" "q3_k_s" "q3_k_m"
                          "iq4_nl" "q4_k_s" "q4_k_m" "iq3_s" "iq3_m" "iq4_xs")))
      'q5_K)
     ((and (not falcon) (/= expert-count 8))
      (cond ((string= mode "q2_k") 'q3_K)
            ((string= mode "iq3_xxs") 'iq3_s)
            ((string= mode "q3_k_m") 'q4_K)
            ((string= mode "q3_k_l") 'q5_K)
            ((string= mode "iq3_m") 'q4_K)
            (t type)))
     ((and falcon (string= mode "q3_k_l")) 'q4_K)
     (t type))))

(defun nl-llm-quantize-attention-output-mix-function (ftype context)
  "Return a resolver MIX-FUNCTION for the b13726 attention-output rule.
CONTEXT may contain :falcon and :expert-count. The callback applies the
adjustment only to `attention_output' tensors."
  (let ((falcon (plist-get context :falcon))
        (experts (or (plist-get context :expert-count) 1)))
    (lambda (default _tensor-name category)
      (if (eq category 'attention_output)
          (nl-llm-quantize-attention-output-adjustment
           default ftype falcon experts)
        default))))

(defun nl-llm-quantize-architecture-adjustment
    (type source-type ftype category tensor-name architecture)
  "Apply b13726 architecture-specific rules to candidate TYPE.
SOURCE-TYPE is the tensor's original GGML type. FTYPE, CATEGORY, TENSOR-NAME,
and ARCHITECTURE select the GLM5_NEXT, MUSE_SPARK, and RAON1_MINI rules."
  (unless (and (nl-llm-ggml-type type) (nl-llm-ggml-type source-type)
               (or (symbolp ftype) (stringp ftype))
               (memq category nl-llm-quantize--tensor-categories)
               (stringp tensor-name)
               (or (symbolp architecture) (stringp architecture)))
    (error "Invalid architecture adjustment arguments"))
  (let ((mode (downcase (if (symbolp ftype) (symbol-name ftype) ftype)))
        (arch (downcase (if (symbolp architecture)
                            (symbol-name architecture) architecture))))
    (cond
     ((and (string= arch "glm5_next")
           (let ((case-fold-search nil))
             (or (string-match-p (regexp-quote "attn_q_a") tensor-name)
                 (string-match-p (regexp-quote "attn_q_b") tensor-name)
                 (string-match-p (regexp-quote "nextn.eh_proj") tensor-name)))
           (not (memq type '(f32 bf16 f16))))
      'q8_0)
     ((and (string= arch "raon1_mini")
           (member mode '("q6_k" "q8_0"))
           (let ((case-fold-search nil))
             (or (string-match-p (regexp-quote "attn_kv_a_mqa.weight") tensor-name)
                 (string-match-p (regexp-quote "attn_k_b.weight") tensor-name)
                 (string-match-p (regexp-quote "attn_v_b.weight") tensor-name))))
      source-type)
     ((and (string= arch "muse_spark")
           (memq category '(ffn_latent attention_gate))
           (memq type nl-llm-quantize--quantized-types)
           (< (* 8.0 (/ (plist-get (nl-llm-ggml-type type) :bytes)
                        (float (plist-get (nl-llm-ggml-type type) :block))))
              (* 8.0 (/ (plist-get (nl-llm-ggml-type 'q8_0) :bytes)
                        (float (plist-get (nl-llm-ggml-type 'q8_0) :block))))))
      'q8_0)
     (t type))))

(defun nl-llm-quantize-architecture-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 architecture rules.
CONTEXT may contain :source-type, :ftype, and :architecture. Resolver callback
arguments provide the candidate type, tensor name, and tensor category."
  (let ((source-type (plist-get context :source-type))
        (ftype (plist-get context :ftype))
        (architecture (plist-get context :architecture)))
    (lambda (default tensor-name category)
      (nl-llm-quantize-architecture-adjustment
       default source-type ftype category tensor-name architecture))))

(defun nl-llm-quantize-q3-k-m-layer-adjustment
    (category layer layer-count attention-index falcon expert-count &optional model-70b)
  "Return b13726 Q3_K_M adjustment for CATEGORY and model context.
LAYER and LAYER-COUNT address FFN-down. ATTENTION-INDEX is the attention-v
counter. FALCON, EXPERT-COUNT, and MODEL-70B apply the reference special cases."
  (unless (and (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0)
               (integerp attention-index) (>= attention-index 0)
               (integerp expert-count) (>= expert-count 0))
    (error "Invalid Q3_K_M layer adjustment arguments"))
  (let ((type
         (cond
          ((nl-llm-quantize-attention-v-category-p category)
           (if (< attention-index 2) 'q5_K 'q4_K))
          ((and (eq category 'attention_k) (= expert-count 8)) 'q8_0)
          ((eq category 'ffn_down)
           (cond ((< layer (/ layer-count 16)) 'q5_K)
                 ((or (not falcon)
                      (nl-llm-quantize-use-more-bits-p layer layer-count)) 'q4_K)
                 (t 'q3_K)))
          ((eq category 'attention_output)
           (cond (falcon 'q3_K)
                 ((= expert-count 8) 'q5_K)
                 (t 'q4_K)))
          ((eq category 'attention_qkv) 'q4_K)
          (t 'q3_K))))
    (cond
     ((and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8)) 'q8_0)
     ((and (nl-llm-quantize-attention-v-category-p category) model-70b
           (memq type '(q3_K q4_K))) 'q5_K)
     (t type))))

(defun nl-llm-quantize-q3-k-m-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 Q3_K_M using CONTEXT.
CONTEXT may contain :attention-index, :ffn-down-index, :ffn-down-count,
:falcon, :expert-count, and :model-70b. The callback applies the relevant
attention counter or FFN-down layer coordinates for each tensor category."
  (let ((attention-index (or (plist-get context :attention-index) 0))
        (down-index (or (plist-get context :ffn-down-index) 0))
        (down-count (or (plist-get context :ffn-down-count) 0))
        (falcon (plist-get context :falcon))
        (experts (or (plist-get context :expert-count) 1))
        (model-70b (plist-get context :model-70b)))
    (lambda (_default _tensor-name category)
      (if (eq category 'ffn_down)
          (nl-llm-quantize-q3-k-m-layer-adjustment
           category down-index down-count attention-index falcon experts model-70b)
        (nl-llm-quantize-q3-k-m-layer-adjustment
         category 0 0 attention-index falcon experts model-70b)))))

(defun nl-llm-quantize-q3-k-l-layer-adjustment
    (category falcon expert-count)
  "Return b13726 Q3_K_L category adjustment for CATEGORY.
Attention-v-like and ordinary attention-output tensors use `q5_K' (Falcon
uses `q4_K' for attention-output); fused QKV uses `q4_K'. Eight-expert
attention-v-like tensors are finally raised to `q8_0'."
  (unless (and (memq category nl-llm-quantize--tensor-categories)
               (integerp expert-count) (>= expert-count 0))
    (error "Invalid Q3_K_L adjustment arguments"))
  (cond
   ((and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8)) 'q8_0)
   ((nl-llm-quantize-attention-v-category-p category) 'q5_K)
   ((and (eq category 'attention_k) (= expert-count 8)) 'q8_0)
   ((eq category 'attention_output) (if falcon 'q4_K 'q5_K))
   ((eq category 'attention_qkv) 'q4_K)
   (t 'q3_K)))

(defun nl-llm-quantize-q3-k-l-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 Q3_K_L using CONTEXT.
CONTEXT may contain :falcon and :expert-count; the adjustment is category
based and needs no layer counter."
  (let ((falcon (plist-get context :falcon))
        (experts (or (plist-get context :expert-count) 1)))
    (lambda (_default _tensor-name category)
      (nl-llm-quantize-q3-k-l-layer-adjustment category falcon experts))))

(defun nl-llm-quantize-q2-k-layer-adjustment
    (category layer layer-count gqa-count expert-count &optional small falcon)
  "Return b13726 Q2_K or Q2_K_S adjustment for CATEGORY.
SMALL selects Q2_K_S rules. GQA-COUNT, EXPERT-COUNT, and FALCON control the
source's category-specific upgrades."
  (unless (and (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0)
               (integerp gqa-count) (>= gqa-count 0)
               (integerp expert-count) (>= expert-count 0))
    (error "Invalid Q2_K layer adjustment arguments"))
  (let ((type
         (cond
          ((nl-llm-quantize-attention-v-category-p category)
           (cond ((>= gqa-count 4) 'q4_K)
                 (small 'q2_K)
                 (t 'q3_K)))
          ((eq category 'ffn_down)
           (cond ((and small (< layer (/ layer-count 8))) 'q4_K)
                 (small 'q2_K)
                 (t 'q3_K)))
          ((and (eq category 'attention_output) (not falcon))
           (cond ((and (not small) (= expert-count 8)) 'q5_K)
                 (small 'q2_K)
                 (t 'q3_K)))
          ((and (eq category 'attention_k) (= expert-count 8)) 'q8_0)
          (t 'q2_K))))
    (if (and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8))
        'q8_0
      type)))

(defun nl-llm-quantize-q2-k-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 Q2_K/Q2_K_S using CONTEXT.
CONTEXT may contain :attention-index, :attention-count, :ffn-down-index,
:ffn-down-count, :gqa-count, :expert-count, :small, and :falcon. The callback
selects the attention or FFN-down index according to CATEGORY."
  (let ((gqa (or (plist-get context :gqa-count) 0))
        (experts (or (plist-get context :expert-count) 1))
        (small (plist-get context :small))
        (falcon (plist-get context :falcon))
        (attention-index (or (plist-get context :attention-index) 0))
        (attention-count (or (plist-get context :attention-count) 0))
        (down-index (or (plist-get context :ffn-down-index) 0))
        (down-count (or (plist-get context :ffn-down-count) 0)))
    (lambda (_default _tensor-name category)
      (if (nl-llm-quantize-attention-v-category-p category)
          (nl-llm-quantize-q2-k-layer-adjustment
           category attention-index attention-count gqa experts small falcon)
        (nl-llm-quantize-q2-k-layer-adjustment
         category down-index down-count gqa experts small falcon)))))

(defun nl-llm-quantize-q4-q5-0-imatrix-adjustment
    (type category layer layer-count has-imatrix &optional expert-count)
  "Return b13726 Q4_0/Q5_0 FFN-down safeguard for TYPE.
When HAS-IMATRIX is non-nil, the first eighth of FFN-down layers use Q4_1
or Q5_1 respectively. Other tensors and later layers retain TYPE."
  (unless (and (memq type '(q4_0 q5_0))
               (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0))
    (error "Invalid Q4_0/Q5_0 imatrix adjustment arguments"))
  (cond
   ((and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8)) 'q8_0)
   ((and (eq category 'attention_k) (eql expert-count 8)) 'q8_0)
   ((and has-imatrix (eq category 'ffn_down) (< layer (/ layer-count 8)))
    (if (eq type 'q4_0) 'q4_1 'q5_1))
   (t type)))

(defun nl-llm-quantize-q4-q5-0-imatrix-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 Q4_0/Q5_0 using CONTEXT.
CONTEXT may contain :layer-index, :layer-count, :has-imatrix, and
:expert-count. The layer values select the initial FFN-down safeguard."
  (let ((layer (or (plist-get context :layer-index) 0))
        (count (or (plist-get context :layer-count) 0))
        (has-imatrix (plist-get context :has-imatrix))
        (experts (or (plist-get context :expert-count) 1)))
    (lambda (default _tensor-name category)
      (if (memq default '(q4_0 q5_0))
          (nl-llm-quantize-q4-q5-0-imatrix-adjustment
           default category layer count has-imatrix experts)
        default))))

(defun nl-llm-quantize-iq3-xs-adjustment
    (category layer layer-count gqa-count expert-count &optional falcon)
  "Return b13726 IQ3_XS adjustment for CATEGORY and model context.
The middle FFN-up/gate layers and attention K/Q tensors use `iq3_xxs';
attention-v may use `q4_K', and eight-expert overrides are applied."
  (unless (and (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0)
               (integerp gqa-count) (>= gqa-count 0)
               (integerp expert-count) (>= expert-count 0))
    (error "Invalid IQ3_XS adjustment arguments"))
  (let ((type
         (cond
          ((nl-llm-quantize-attention-v-category-p category)
           (if (>= gqa-count 4) 'q4_K 'iq3_s))
          ((and (eq category 'attention_k) (= expert-count 8)) 'q8_0)
          ((memq category '(attention_k attention_q)) 'iq3_xxs)
          ((and (memq category '(ffn_gate ffn_up))
                (>= layer (/ layer-count 8))
                (< layer (/ (* 7 layer-count) 8))) 'iq3_xxs)
          ((and (eq category 'attention_output) (not falcon) (= expert-count 8))
           'q5_K)
          (t 'iq3_s))))
    (if (and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8))
        'q8_0
      type)))

(defun nl-llm-quantize-iq3-xs-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 IQ3_XS using CONTEXT.
CONTEXT may contain :layer-index, :layer-count, :gqa-count, :expert-count,
and :falcon for the category-specific mix rules."
  (let ((layer (or (plist-get context :layer-index) 0))
        (count (or (plist-get context :layer-count) 0))
        (gqa (or (plist-get context :gqa-count) 0))
        (experts (or (plist-get context :expert-count) 1))
        (falcon (plist-get context :falcon)))
    (lambda (_default _tensor-name category)
      (nl-llm-quantize-iq3-xs-adjustment
       category layer count gqa experts falcon))))

(defun nl-llm-quantize-iq3-xxs-adjustment
    (category layer layer-count gqa-count expert-count has-imatrix &optional falcon)
  "Return b13726 IQ3_XXS adjustment for CATEGORY and model context.
GQA-COUNT, EXPERT-COUNT, HAS-IMATRIX, and FALCON control the reference
attention and FFN-down rules."
  (unless (and (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0)
               (integerp gqa-count) (>= gqa-count 0)
               (integerp expert-count) (>= expert-count 0))
    (error "Invalid IQ3_XXS adjustment arguments"))
  (cond
   ((nl-llm-quantize-attention-v-category-p category)
    (cond ((= expert-count 8) 'q8_0)
          ((>= gqa-count 4) 'q4_K)
          (has-imatrix 'iq3_xxs)
          (t 'iq3_s)))
   ((and (eq category 'attention_k) (= expert-count 8)) 'q8_0)
   ((eq category 'attention_k) 'iq2_s)
   ((eq category 'attention_q) 'iq2_s)
   ((eq category 'ffn_down)
    (if (and (not has-imatrix) (< layer (/ layer-count 8))) 'q4_K
      (if has-imatrix 'iq3_xxs 'q3_K)))
   ((and (eq category 'attention_output) (not falcon))
    (if (= expert-count 8) 'q5_K 'iq3_s))
   (t 'iq3_xxs)))

(defun nl-llm-quantize-iq3-xxs-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 IQ3_XXS using CONTEXT.
CONTEXT may contain :layer-index, :layer-count, :gqa-count, :expert-count,
:has-imatrix, and :falcon for the category-specific mix rules."
  (let ((layer (or (plist-get context :layer-index) 0))
        (count (or (plist-get context :layer-count) 0))
        (gqa (or (plist-get context :gqa-count) 0))
        (experts (or (plist-get context :expert-count) 1))
        (has-imatrix (plist-get context :has-imatrix))
        (falcon (plist-get context :falcon)))
    (lambda (_default _tensor-name category)
      (nl-llm-quantize-iq3-xxs-adjustment
       category layer count gqa experts has-imatrix falcon))))

(defun nl-llm-quantize-iq3-s-m-adjustment
    (ftype category gqa-count expert-count &optional falcon model-70b)
  "Return b13726 IQ3_S or IQ3_M adjustment for CATEGORY.
FTYPE is `iq3_s' or `iq3_m'. GQA-COUNT, EXPERT-COUNT, FALCON, and MODEL-70B
control the source's category and architecture upgrades."
  (unless (and (memq ftype '(iq3_s iq3_m))
               (memq category nl-llm-quantize--tensor-categories)
               (integerp gqa-count) (>= gqa-count 0)
               (integerp expert-count) (>= expert-count 0))
    (error "Invalid IQ3_S/IQ3_M adjustment arguments"))
  (let ((type
         (cond
          ((nl-llm-quantize-attention-v-category-p category)
           (if (or (eq ftype 'iq3_m) (>= gqa-count 4)) 'q4_K 'iq3_s))
          ((and (eq category 'attention_k) (= expert-count 8)) 'q8_0)
          ((and (eq ftype 'iq3_m) (eq category 'attention_output))
           (if (and (not falcon) (= expert-count 8)) 'q5_K
             (if falcon 'iq3_s 'q4_K)))
          ((and (eq ftype 'iq3_s) (eq category 'attention_output)
                (not falcon) (= expert-count 8)) 'q5_K)
          ((and (eq ftype 'iq3_m) (eq category 'attention_qkv)) 'q4_K)
          (t 'iq3_s))))
    (cond
     ((and (nl-llm-quantize-attention-v-category-p category) (= expert-count 8)) 'q8_0)
     ((and (nl-llm-quantize-attention-v-category-p category) model-70b
           (memq type '(q3_K q4_K))) 'q5_K)
     (t type))))

(defun nl-llm-quantize-iq3-s-m-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 IQ3_S/IQ3_M using CONTEXT.
CONTEXT may contain :gqa-count, :expert-count, :falcon, and :model-70b.
It may also contain :ftype to select IQ3_S versus IQ3_M; the resolver's
DEFAULT is used when :ftype is absent."
  (let ((gqa (or (plist-get context :gqa-count) 0))
        (experts (or (plist-get context :expert-count) 1))
        (falcon (plist-get context :falcon))
        (model-70b (plist-get context :model-70b))
        (ftype (plist-get context :ftype)))
    (lambda (default _tensor-name category)
      (nl-llm-quantize-iq3-s-m-adjustment
       (or ftype default) category gqa experts falcon model-70b))))

(defun nl-llm-quantize-iq4-nl-xs-adjustment
    (type category layer layer-count gqa-count expert-count has-imatrix &optional falcon)
  "Return b13726 IQ4_NL/IQ4_XS adjustment for CATEGORY.
TYPE selects `iq4_nl' or `iq4_xs'. GQA_COUNT, EXPERT_COUNT, HAS-IMATRIX,
and FALCON control attention-v, FFN-down, and attention-output rules."
  (unless (and (memq type '(iq4_nl iq4_xs))
               (memq category nl-llm-quantize--tensor-categories)
               (integerp layer) (>= layer 0)
               (integerp layer-count) (>= layer-count 0)
               (integerp gqa-count) (>= gqa-count 0)
               (integerp expert-count) (>= expert-count 0))
    (error "Invalid IQ4_NL/IQ4_XS adjustment arguments"))
  (cond
   ((nl-llm-quantize-attention-v-category-p category)
    (cond ((= expert-count 8) 'q8_0)
          ((>= gqa-count 4) 'q5_K)
          (t type)))
   ((and (eq category 'attention_k) (= expert-count 8)) 'q8_0)
   ((and (eq category 'ffn_down) (not has-imatrix) (< layer (/ layer-count 8))) 'q5_K)
   ((and (eq category 'attention_output) (not falcon) (= expert-count 8)) 'q5_K)
   (t type)))

(defun nl-llm-quantize-iq4-nl-xs-mix-function (context)
  "Return a resolver MIX-FUNCTION for b13726 IQ4_NL/IQ4_XS using CONTEXT.
CONTEXT may contain :layer-index, :layer-count, :gqa-count, :expert-count,
:has-imatrix, and :falcon for category-specific adjustments."
  (let ((layer (or (plist-get context :layer-index) 0))
        (count (or (plist-get context :layer-count) 0))
        (gqa (or (plist-get context :gqa-count) 0))
        (experts (or (plist-get context :expert-count) 1))
        (has-imatrix (plist-get context :has-imatrix))
        (falcon (plist-get context :falcon)))
    (lambda (default _tensor-name category)
      (nl-llm-quantize-iq4-nl-xs-adjustment
       default category layer count gqa experts has-imatrix falcon))))

(defun nl-llm-quantize-mix-function-for-ftype (ftype context)
  "Build the b13726 resolver callback for FTYPE and model CONTEXT.
FTYPE is a symbol or string naming a llama quantization mode. CONTEXT is a
plist consumed by the selected family rule; when it contains :architecture,
the architecture rule is applied after family and attention-output rules.
Return a callback even when the selected ftype needs no family adjustment;
that callback preserves DEFAULT outside the reference's output rules."
  (unless (or (symbolp ftype) (stringp ftype))
    (error "Invalid quantization ftype %S" ftype))
  (let* ((name (downcase (if (symbolp ftype) (symbol-name ftype) ftype)))
         (context (copy-sequence context))
         (_context-type (when (member name '("iq2_xxs" "iq2_xs" "iq1_s"
                                               "iq2_s" "iq2_m" "iq1_m"))
                          (setq context (plist-put context :type
                                                   (intern name)))))
         (_context-iq3 (when (member name '("iq3_s" "iq3_m"))
                         (setq context (plist-put context :ftype
                                                  (intern name)))))
         (_context-small (when (string= name "q2_k_s")
                           (setq context (plist-put context :small t))))
         (family
          (cond
           ((string= name "q4_k_m") #'nl-llm-quantize-q4-k-m-mix-function)
           ((string= name "q5_k_m") #'nl-llm-quantize-q5-k-m-mix-function)
           ((string= name "q4_k_s") #'nl-llm-quantize-q4-k-s-mix-function)
           ((string= name "q3_k_m") #'nl-llm-quantize-q3-k-m-mix-function)
           ((string= name "q3_k_l") #'nl-llm-quantize-q3-k-l-mix-function)
           ((member name '("q2_k" "q2_k_s")) #'nl-llm-quantize-q2-k-mix-function)
           ((member name '("q4_0" "q5_0"))
            #'nl-llm-quantize-q4-q5-0-imatrix-mix-function)
           ((string= name "iq3_xs") #'nl-llm-quantize-iq3-xs-mix-function)
           ((string= name "iq3_xxs") #'nl-llm-quantize-iq3-xxs-mix-function)
           ((member name '("iq3_s" "iq3_m"))
            #'nl-llm-quantize-iq3-s-m-mix-function)
           ((member name '("iq4_nl" "iq4_xs"))
            #'nl-llm-quantize-iq4-nl-xs-mix-function)
           ((member name '("iq2_xxs" "iq2_xs" "iq1_s" "iq2_s" "iq2_m" "iq1_m"))
            #'nl-llm-quantize-iq1-iq2-mix-function)
           ((string= name "mxfp4_moe")
            #'nl-llm-quantize-mxfp4-moe-mix-function)
           (t nil)))
         (base (and family (funcall family context)))
         (output (nl-llm-quantize-attention-output-mix-function
                  (intern name) context))
         (architecture-name (plist-get context :architecture))
         (floor (and architecture-name
                     (string= (downcase (if (symbolp architecture-name)
                                            (symbol-name architecture-name)
                                          architecture-name))
                              "raon1_mini")
                     (nl-llm-quantize-raon1-mini-floor-mix-function
                      (intern name) context)))
         (architecture (and architecture-name
                            (nl-llm-quantize-architecture-mix-function context))))
    (lambda (default tensor-name category)
      (let* ((expert-count (or (plist-get context :expert-count) 1))
             (layer-context
              (if (and (> expert-count 1) (eq category 'ffn_down))
                  (let* ((count (or (plist-get context :ffn-down-count)
                                    (plist-get context :layer-count)))
                         (layer-info
                          (nl-llm-quantize-layer-info 0 count expert-count
                                                      tensor-name))
                         (copy (copy-sequence context)))
                    (setq copy (plist-put copy :layer-index (car layer-info))
                          copy (plist-put copy :layer-count (cdr layer-info))
                          copy (plist-put copy :ffn-down-index (car layer-info))
                          copy (plist-put copy :ffn-down-count (cdr layer-info)))
                    copy)
                context))
             (output-or-tied
              (or (eq category 'output)
                  (and (eq category 'token_embd)
                       (plist-get context :tied-embeddings))))
             (type
              (cond
               (output-or-tied
                (nl-llm-quantize-output-tensor-adjustment
                 default name architecture-name (plist-get context :columns)))
               ((eq category 'token_embd)
                (nl-llm-quantize-token-embedding-adjustment default name))
               (t
                (if (and family (not (eq layer-context context)))
                    (funcall (funcall family layer-context)
                             default tensor-name category)
                  (if base (funcall base default tensor-name category) default)))))
             (type (if output-or-tied type
                     (funcall output type tensor-name category)))
             (type (if floor (funcall floor type tensor-name category) type)))
        (if architecture
            (funcall architecture type tensor-name category)
          type)))))

(defconst nl-llm-quantize--quantized-types
  '(q1_0 q2_0 q4_0 q4_1 q5_0 q5_1 q8_0 q8_1 q2_K q3_K q4_K q5_K q6_K q8_K
    iq2_xxs iq2_xs iq3_xxs iq1_s iq4_nl iq3_s iq2_s iq4_xs iq1_m tq1_0 tq2_0
    mxfp4 nvfp4 ptq1_0)
  "b13726 `ggml_is_quantized' types from ggml type traits.")

(defun nl-llm-quantize-resolve-tensor-type
    (tensor-name category source-type default-type overrides options &optional mix-function)
  "Resolve b13726 user pins and pure-mode precedence for one tensor.
CATEGORY is `token_embd', `output', or another category symbol. OVERRIDES
is an ordered tensor type regex list. OPTIONS is a plist supporting
:target-active, :target-bpw, :target-size, :allows-quantization, :pure,
:token-embedding-type, :output-tensor-type, :columns, :ftype,
:mix-context, and :tied-embeddings. MIX-FUNCTION, when supplied, takes
precedence over the callback built from OPTIONS. A callback receives default
type, tensor name, and category when automatic mix adjustment is enabled."
  (let* ((allows (if (plist-member options :allows-quantization)
                     (plist-get options :allows-quantization) t))
         (token-type (plist-get options :token-embedding-type))
         (output-type (plist-get options :output-tensor-type))
         (target-bpw (plist-get options :target-bpw))
         (target-size (plist-get options :target-size))
         (columns (plist-get options :columns))
         (tied-embeddings
          (if (plist-member options :tied-embeddings)
              (plist-get options :tied-embeddings)
            (plist-get (plist-get options :mix-context) :tied-embeddings)))
         (target-active (or (plist-get options :target-active)
                            (and (numberp target-bpw) (/= target-bpw -1.0))
                            (and (numberp target-size) (/= target-size -1))))
         (ftype (plist-get options :ftype))
         (mix-context (copy-sequence (plist-get options :mix-context)))
         (_context-columns (when (plist-member options :columns)
                             (setq mix-context
                                   (plist-put mix-context :columns columns))))
         (_context-tied (when (plist-member options :tied-embeddings)
                          (setq mix-context
                                (plist-put mix-context :tied-embeddings
                                           tied-embeddings))))
         (_context-ftype (when ftype
                           (setq mix-context (plist-put mix-context :ftype ftype))))
         (_context-source-type (setq mix-context
                                     (plist-put mix-context :source-type source-type)))
         (effective-mix (or mix-function
                            (and ftype (not target-active) allows
                                 (not (plist-get options :pure))
                                 (nl-llm-quantize-mix-function-for-ftype
                                  ftype mix-context))))
         (manual (nl-llm-quantize-tensor-type-override tensor-name overrides))
         (named-layer (and (eq category 'token_embd)
                           (string= tensor-name "per_layer_token_embd.weight")
                           manual)))
    (cond
     ((or target-active (not allows)) source-type)
     ((and (eq category 'token_embd) token-type (not named-layer)) token-type)
     ((and output-type
           (or (eq category 'output)
               (and (eq category 'token_embd) tied-embeddings)))
      output-type)
     ((and (eq category 'token_embd) ftype
           (string= (upcase (if (symbolp ftype)
                                (symbol-name ftype) ftype))
                    "MXFP4_MOE"))
      (if (nl-llm-quantize-tensor-expert-p tensor-name) 'mxfp4 'q8_0))
     (t
      (let* ((quantized (memq default-type nl-llm-quantize--quantized-types))
             (chosen (cond
                      ((and quantized manual) manual)
                      ((and quantized (not (plist-get options :pure)) effective-mix)
                       (funcall effective-mix default-type tensor-name category))
                      (t default-type)))
             (chosen
              (if (and quantized
                       (eq category 'token_embd) tied-embeddings)
                  (let ((ftype-name
                         (upcase (if (symbolp ftype)
                                     (symbol-name ftype) (or ftype "")))))
                    (cond
                   ((string= ftype-name "MXFP4_MOE") 'q8_0)
                   ((or (plist-get mix-context :falcon)
                        (and columns
                             (/= (% columns
                                    (plist-get (nl-llm-ggml-type chosen) :block))
                                 0)))
                    'q8_0)
                   ((member ftype-name
                            '("IQ2_XXS" "IQ2_XS" "IQ3_XXS" "IQ1_S"
                              "IQ2_S" "IQ2_M" "IQ1_M"))
                    'q5_K)
                   ((not (eq chosen 'q8_0)) 'q6_K)
                   (t chosen)))
                chosen)))
        (if (and quantized columns)
            (nl-llm-quantize-compatible-type-for chosen columns)
          chosen))))))

(defun nl-llm-quantize-resolve-tensor-list (tensors overrides options)
  "Resolve ordered TENSORS while maintaining llama.cpp's mix counters.
Each tensor is a plist with :name, :source-type, and :default-type; an
optional :category overrides the category inferred from its name. OVERRIDES
is the ordered tensor-type override list. OPTIONS is passed to
`nl-llm-quantize-resolve-tensor-type'; its :mix-context may include model
flags and :ffn-down-count (or :layer-count). Return ordered plists containing
each :name, :category, and resolved :type. The counters follow model tensor
order, and attention-v count covers the whole list as in b13726's state init.
This resolver is shared by the file-level GGUF quantization API."
  (unless (and (listp tensors) (listp overrides) (listp options))
    (error "Invalid tensor-list resolver arguments"))
  (let* ((base-context (copy-sequence (plist-get options :mix-context)))
         (attention-count
          (cl-count-if
           (lambda (tensor)
             (let ((category (or (plist-get tensor :category)
                                 (nl-llm-quantize-tensor-category
                                  (plist-get tensor :name)))))
               (nl-llm-quantize-attention-v-category-p category)))
           tensors))
         (down-count
          (or (plist-get base-context :ffn-down-count)
              (plist-get base-context :layer-count)
              (cl-count-if
               (lambda (tensor)
                 (eq (or (plist-get tensor :category)
                         (nl-llm-quantize-tensor-category
                          (plist-get tensor :name)))
                     'ffn_down))
               tensors)))
         (attention-index 0)
         (down-index 0)
         (result nil))
    (dolist (tensor tensors (nreverse result))
      (let* ((name (plist-get tensor :name))
             (category (or (plist-get tensor :category)
                           (nl-llm-quantize-tensor-category name)))
             (source-type (plist-get tensor :source-type))
             (default-type (plist-get tensor :default-type))
             (manual (nl-llm-quantize-tensor-type-override name overrides))
             (target-bpw (plist-get options :target-bpw))
             (target-size (plist-get options :target-size))
             (target-active
              (or (plist-get options :target-active)
                  (and (numberp target-bpw) (/= target-bpw -1.0))
                  (and (numberp target-size) (/= target-size -1))))
             (allows
              (if (plist-member tensor :allows-quantization)
                  (plist-get tensor :allows-quantization)
                (if (plist-member options :allows-quantization)
                    (plist-get options :allows-quantization)
                  t)))
             (automatic
              (and allows (not target-active) (not (plist-get options :pure))
                   (memq default-type nl-llm-quantize--quantized-types)
                   (not manual)))
             (context (copy-sequence base-context))
             (local-options (copy-sequence options)))
        (unless (and (stringp name) (memq category nl-llm-quantize--tensor-categories)
                     source-type default-type)
          (error "Invalid tensor-list entry %S" tensor))
        (when (plist-member tensor :allows-quantization)
          (setq local-options
                (plist-put local-options :allows-quantization allows)))
        (when (plist-member tensor :columns)
          (setq local-options
                (plist-put local-options :columns (plist-get tensor :columns))))
        (setq context (plist-put context :attention-index attention-index)
              context (plist-put context :attention-count attention-count)
              context (plist-put context :ffn-down-index down-index)
              context (plist-put context :ffn-down-count down-count)
              local-options (plist-put local-options :mix-context context))
        (push (list :name name :category category
                    :type (nl-llm-quantize-resolve-tensor-type
                           name category source-type default-type overrides
                           local-options))
              result)
        (when automatic
          (when (nl-llm-quantize-attention-v-category-p category)
            (setq attention-index (1+ attention-index)))
          (when (eq category 'ffn_down)
            (setq down-index (1+ down-index))))))))

(defun nl-llm-quantize--gguf-directory-u32 (raw offset)
  "Read an unsigned 32-bit value from RAW at OFFSET, checking its extent."
  (when (> (+ offset 4) (length raw))
    (error "Truncated GGUF at byte %d" offset))
  (nl-llm-ggml--read-u32le raw offset))

(defun nl-llm-quantize--gguf-directory-from-prefix (raw file-size)
  "Parse the GGUF directory in RAW, whose complete file has FILE-SIZE bytes.
Signal `Truncated GGUF' when RAW does not yet contain the complete header."
  (let ((size (length raw)))
    (unless (and (>= size 24) (string= (substring raw 0 4) "GGUF"))
      (if (< size 24) (error "Truncated GGUF header")
        (error "Invalid GGUF magic")))
    (let* ((version (nl-llm-quantize--gguf-directory-u32 raw 4))
           (n-tensors (nl-llm-quantize--gguf-u64 raw 8))
           (n-kv (nl-llm-quantize--gguf-u64 raw 16))
           (metadata nil) (tensors nil) (seen (make-hash-table :test 'equal))
           (alignment nil) (expected-tensor-offset 0) (last-tensor-end 0)
           (offset 24))
      (unless (memq version '(2 3))
        (error "Unsupported GGUF version %d" version))
      (when (or (> n-tensors file-size) (> n-kv file-size))
        (error "Invalid GGUF table sizes"))
      (dotimes (_ n-kv)
        (let* ((entry-start offset)
               (key-pair (nl-llm-quantize--gguf-string raw offset))
               (key (car key-pair)) (type-offset (cdr key-pair))
               (type (nl-llm-quantize--gguf-directory-u32 raw type-offset))
               (value-pair
                (nl-llm-quantize--gguf-metadata-value raw (+ type-offset 4) type)))
          (when (assoc key metadata)
            (error "Duplicate GGUF metadata key %s" key))
          (push (cons key (list :type type :value (car value-pair)
                                :raw (substring raw entry-start (cdr value-pair))))
                metadata)
          (setq offset (cdr value-pair))))
      (setq metadata (nreverse metadata))
      (setq alignment
            (or (nl-llm-quantize--gguf-get metadata "general.alignment") 32))
      (when (and (assoc "general.alignment" metadata)
                 (/= (nl-llm-quantize--gguf-type metadata "general.alignment") 4))
        (error "GGUF general.alignment must be UINT32"))
      (unless (and (integerp alignment) (> alignment 0)
                   (= (logand alignment (1- alignment)) 0))
        (error "Invalid GGUF alignment %S" alignment))
      (dotimes (_ n-tensors)
        (let* ((name-pair (nl-llm-quantize--gguf-string raw offset))
               (name (car name-pair)) (cursor (cdr name-pair))
               (n-dims (nl-llm-quantize--gguf-directory-u32 raw cursor))
               (cursor (+ cursor 4)) (dims nil) (elements 1))
          (unless (and (> n-dims 0) (<= n-dims 4))
            (error "Invalid GGUF tensor dimensions for %s" name))
          (dotimes (_ n-dims)
            (let ((dim (nl-llm-quantize--gguf-u64 raw cursor)))
              (when (= dim 0) (error "Empty GGUF tensor dimension for %s" name))
              (push dim dims)
              (setq elements (* elements dim) cursor (+ cursor 8))))
          (setq dims (nreverse dims))
          (let* ((type-id (nl-llm-quantize--gguf-directory-u32 raw cursor))
                 (tensor-offset (nl-llm-quantize--gguf-u64 raw (+ cursor 4)))
                 (type (cdr (assq type-id nl-llm-ggml--enum-names)))
                 (description (and type (nl-llm-ggml-type type)))
                 (block (and description (plist-get description :block)))
                 (block-bytes (and description (plist-get description :bytes))))
            (unless description
              (error "Unknown GGUF tensor type id %d for %s" type-id name))
            (unless (= (% (car dims) block) 0)
              (error "GGUF tensor %s has non-block-aligned first dimension" name))
            (unless (= tensor-offset expected-tensor-offset)
              (error "GGUF tensor %s offset %d does not match expected %d"
                     name tensor-offset expected-tensor-offset))
            (when (or (gethash name seen)
                      (> (+ tensor-offset (* (/ elements block) block-bytes))
                         file-size))
              (error "Invalid or duplicate GGUF tensor %s" name))
            (puthash name t seen)
            (push (list :name name :dimensions dims :elements elements
                        :type type :type-id type-id :offset tensor-offset
                        :byte-size (* (/ elements block) block-bytes))
                  tensors)
            (setq last-tensor-end
                  (+ tensor-offset (* (/ elements block) block-bytes)))
            (setq expected-tensor-offset
                  (* (/ (+ tensor-offset (* (/ elements block) block-bytes)
                           (1- alignment)) alignment)
                     alignment))
            (setq offset (+ cursor 12)))))
      (setq tensors (nreverse tensors))
      (let ((data-start
             (if tensors
                 (* (/ (+ offset (1- alignment)) alignment) alignment)
               offset)))
        (when (and tensors
                   (> (+ data-start last-tensor-end) file-size))
          (error "GGUF tensor payload exceeds file size"))
        (list :version version :alignment alignment :metadata metadata
              :tensors tensors :data-start data-start :file-size file-size)))))

(defun nl-llm-quantize-read-gguf-directory (file)
  "Read FILE's GGUF metadata and tensor directory without reading payloads.
Return version, alignment, metadata entries, tensor shapes/types/relative
offsets, aligned data-start, and file-size.  Prefix reads grow only as needed
to cover the directory, so model payloads are not copied into Lisp memory."
  (unless (file-readable-p file) (error "Cannot read GGUF file %s" file))
  (let* ((file-size (file-attribute-size (file-attributes file)))
         (prefix-size (min file-size 4096))
         (result nil) (done nil))
    (while (not done)
      (let ((raw
             (with-temp-buffer
               (set-buffer-multibyte nil)
               (let ((coding-system-for-read 'binary))
                 (insert-file-contents-literally file nil 0 prefix-size))
               (buffer-substring-no-properties (point-min) (point-max)))))
        (condition-case err
            (setq result
                  (nl-llm-quantize--gguf-directory-from-prefix raw file-size)
                  done t)
          (error
           (let ((message (error-message-string err)))
             (if (and (< prefix-size file-size)
                      (or (string-prefix-p "Truncated GGUF" message)
                          (eq (car err) 'args-out-of-range)))
                 (setq prefix-size (min file-size (* 2 prefix-size)))
               (signal (car err) (cdr err))))))))
    (plist-put result :path file)))

(defun nl-llm-quantize-read-gguf-model (file)
  "Read FILE and merge all b13726 split shards into one virtual directory.
Each tensor retains its source path and data start so the normal range reader
can stream it without concatenating shard payloads in memory."
  (let* ((first (nl-llm-quantize-read-gguf-directory file))
         (metadata (plist-get first :metadata))
         (split-count (or (nl-llm-quantize--gguf-get metadata "split.count") 1)))
    (unless (and (integerp split-count) (> split-count 0))
      (error "Invalid GGUF split count in %s" file))
    (if (= split-count 1)
        first
      (unless (string-match
               "\\`\\(.*\\)-\\([0-9][0-9][0-9][0-9][0-9]\\)-of-\\([0-9][0-9][0-9][0-9][0-9]\\)\\.gguf\\'"
               file)
        (error "Split GGUF path does not contain a shard index: %s" file))
      (let* ((prefix (match-string 1 file))
             (input-shard (1- (string-to-number (match-string 2 file))))
             (input-count (string-to-number (match-string 3 file)))
             (declared-tensors
              (nl-llm-quantize--gguf-get metadata "split.tensors.count"))
             (base-metadata
              (cl-remove-if
               (lambda (entry)
                 (member (car entry)
                         '("split.no" "split.count" "split.tensors.count")))
               metadata))
             (tensors nil) (seen (make-hash-table :test 'equal))
             (shards nil))
        (unless (and (= input-count split-count) (>= input-shard 0)
                     (< input-shard split-count))
          (error "Split GGUF filename does not match metadata: %s" file))
        (unless (and (integerp declared-tensors) (>= declared-tensors 0))
          (error "Split GGUF is missing split.tensors.count"))
        (dotimes (index split-count)
          (let* ((path (nl-llm-quantize--split-path prefix index split-count))
                 (shard (if (string= path file) first
                          (nl-llm-quantize-read-gguf-directory path)))
                 (shard-metadata (plist-get shard :metadata))
                 (normalized-metadata
                  (cl-remove-if
                   (lambda (entry)
                     (member (car entry)
                             '("split.no" "split.count" "split.tensors.count")))
                   shard-metadata)))
            (unless (and (= (or (nl-llm-quantize--gguf-get shard-metadata "split.no") -1)
                            index)
                         (= (or (nl-llm-quantize--gguf-get shard-metadata "split.count") -1)
                            split-count)
                         (= (or (nl-llm-quantize--gguf-get shard-metadata
                                                           "split.tensors.count") -1)
                            declared-tensors)
                         (= (plist-get shard :version) (plist-get first :version))
                         (= (plist-get shard :alignment) (plist-get first :alignment))
                         (equal normalized-metadata base-metadata))
              (error "GGUF shard %d metadata does not match %s" index path))
            (push path shards)
            (dolist (tensor (plist-get shard :tensors))
              (let ((name (plist-get tensor :name)))
                (when (gethash name seen)
                  (error "Duplicate tensor %s across GGUF shards" name))
                (puthash name t seen)
                (let ((copy (copy-sequence tensor)))
                  (setq copy (plist-put copy :source-path path)
                        copy (plist-put copy :source-data-start
                                        (plist-get shard :data-start))
                        copy (plist-put copy :source-shard index))
                  (push copy tensors))))))
        (setq tensors (nreverse tensors))
        (unless (= (length tensors) declared-tensors)
          (error "GGUF split tensor count mismatch: declared %d, read %d"
                 declared-tensors (length tensors)))
        (setq first (plist-put first :tensors tensors))
        (setq first (plist-put first :source-shards (nreverse shards)))
        (setq first (plist-put first :source-split-count split-count))
        first))))

(defun nl-llm-quantize-read-gguf-tensor-range
    (directory tensor relative-offset byte-count)
  "Read BYTE-COUNT bytes from TENSOR at RELATIVE-OFFSET in DIRECTORY.
DIRECTORY is returned by `nl-llm-quantize-read-gguf-directory'. The range is
checked against the tensor and fetched directly from the GGUF file, allowing a
caller to process large payloads a piece at a time. Return unibyte bytes."
  (let* ((file (or (plist-get tensor :source-path)
                   (plist-get directory :path)))
         (data-start (or (plist-get tensor :source-data-start)
                         (plist-get directory :data-start)))
         (tensor-size (plist-get tensor :byte-size))
         (tensor-offset (plist-get tensor :offset)))
    (unless (and (stringp file) (integerp data-start)
                 (integerp tensor-size) (integerp tensor-offset)
                 (integerp relative-offset) (>= relative-offset 0)
                 (integerp byte-count) (>= byte-count 0)
                 (<= (+ relative-offset byte-count) tensor-size))
      (error "Invalid GGUF tensor byte range"))
    (let ((begin (+ data-start tensor-offset relative-offset))
          (end (+ data-start tensor-offset relative-offset byte-count)))
      (when (> end (file-attribute-size (file-attributes file)))
        (error "GGUF tensor byte range exceeds file size"))
      (with-temp-buffer
        (set-buffer-multibyte nil)
        (let ((coding-system-for-read 'binary))
          (insert-file-contents-literally file nil begin end))
        (let ((bytes (buffer-substring-no-properties (point-min) (point-max))))
          (unless (= (length bytes) byte-count)
            (error "Short GGUF tensor range read"))
          bytes)))))

(defun nl-llm-quantize-target-sample-gguf-tensor
    (directory tensor &optional has-activations values activations)
  "Read sampled float rows of TENSOR from GGUF DIRECTORY.
HAS-ACTIVATIONS selects b13726's larger sampling budget.  VALUES and
ACTIVATIONS are optional float vectors with either one row's width or one row
per tensor slice.  They are broadcast or split the same way as b13726's
side-data vectors.  Return a plist with :indices and :slices; each slice has
:n-rows, :rows, and the optional :values and :activations vectors expected by
`nl-llm-quantize-target-score-candidates'."
  (let* ((dimensions (plist-get tensor :dimensions))
         (columns (car dimensions))
         (rows (cadr dimensions))
         (slices (or (nth 2 dimensions) 1))
         (name (plist-get tensor :name)))
    (unless (and (stringp name) (integerp columns) (> columns 0)
                 (integerp rows) (> rows 0) (integerp slices) (> slices 0)
                 (or (null values)
                     (and (vectorp values) (cl-every #'numberp values)))
                 (or (null activations)
                     (and (vectorp activations)
                          (cl-every #'numberp activations))))
      (error "Invalid GGUF target sampling tensor or side data"))
    (let* ((sampled (nl-llm-quantize-target-sample-rows
                     name columns rows slices has-activations))
           (indices (plist-get sampled :indices))
           (source (nl-llm-ggml-type (plist-get tensor :type)))
           (row-bytes (* (/ columns (plist-get source :block))
                         (plist-get source :bytes)))
           (values-size (and values (length values)))
           (activations-size (and activations (length activations)))
           (result nil))
      (dolist (side (list (cons "values" values-size)
                          (cons "activations" activations-size)))
        (let ((size (cdr side)))
          (when (and size (/= size columns) (/= size (* columns slices)))
            (error "GGUF target %s side data width mismatch" (car side)))))
      (cl-loop for slice-index from 0 below slices
               for slice-indices in indices
               for decoded =
               (mapcar
                (lambda (row-index)
                  (nl-llm-ggml-decode
                   (plist-get source :name)
                   (nl-llm-quantize-read-gguf-tensor-range
                    directory tensor
                    (* (+ (* slice-index rows) row-index) row-bytes)
                    row-bytes)
                   columns))
                (append slice-indices nil))
               for value-offset = (if (and values-size (= values-size (* columns slices)))
                                      (* slice-index columns) 0)
               for activation-offset = (if (and activations-size
                                                (= activations-size (* columns slices)))
                                           (* slice-index columns) 0)
               do (push
                   (append (list :n-rows rows
                                 :sampled-rows (length slice-indices)
                                 :rows decoded)
                           (and values
                                (list :values (cl-subseq values value-offset
                                                        (+ value-offset columns))))
                           (and activations
                                (list :activations
                                      (cl-subseq activations activation-offset
                                                 (+ activation-offset columns)))))
                   result))
      (list :rows-per-slice (plist-get sampled :rows-per-slice)
            :indices indices :slices (nreverse result)))))

(defun nl-llm-quantize--gguf-worker-count (requested rows)
  "Return a usable worker count for REQUESTED threads and ROWS rows."
  (let ((available
         (if (and (integerp requested) (> requested 0))
             requested
           (if (fboundp 'num-processors) (or (num-processors) 1) 1))))
    (max 1 (min (max rows 1) (max available 1)))))

(defun nl-llm-quantize--gguf-map-row-ranges (rows threads worker)
  "Apply WORKER to ordered contiguous ranges of ROWS using THREADS."
  (let* ((count (nl-llm-quantize--gguf-worker-count threads rows))
         (base (/ rows count))
         (extra (% rows count))
         (start 0)
         (workers nil)
         (result nil))
    (dotimes (index count)
      (let* ((length (+ base (if (< index extra) 1 0)))
             (range-start start))
        (if (and (> count 1) (fboundp 'make-thread) (fboundp 'thread-join))
            (push (make-thread
                   (lambda () (funcall worker range-start length))
                   "nl-llm-quantize-row-worker")
                  workers)
          (setq result (nconc result (funcall worker range-start length))))
        (setq start (+ start length))))
    (dolist (thread (nreverse workers))
      (setq result (nconc result (thread-join thread))))
    result))

(defun nl-llm-quantize--gguf-convert-row-range
    (directory tensor source-symbol target-symbol imatrix row-elements
               rows-per-expert source-row-size target-row-size first-row count)
  "Read and convert COUNT rows starting at FIRST-ROW in DIRECTORY."
  (let ((result nil))
    (dotimes (index count)
      (let* ((row (+ first-row index))
             (raw (nl-llm-quantize-read-gguf-tensor-range
                   directory tensor (* row source-row-size) source-row-size))
             (values (nl-llm-ggml-decode source-symbol raw row-elements))
             (weight-offset (and imatrix
                                 (* (/ row rows-per-expert) row-elements)))
             (weights (and weight-offset
                           (cl-subseq imatrix weight-offset
                                      (+ weight-offset row-elements))))
             (encoded (nl-llm-ggml-encode target-symbol values weights)))
        (unless (= (length encoded) target-row-size)
          (error "GGUF encoder returned the wrong row size for %s"
                 (plist-get tensor :name)))
        (push encoded result)))
    (nreverse result)))

(defun nl-llm-quantize-convert-gguf-tensor
    (directory tensor target-type &optional imatrix threads)
  "Convert one GGUF TENSOR in DIRECTORY to TARGET-TYPE and return its bytes.
Rows are read, decoded, and encoded separately. IMATRIX, when supplied, has
one row-width vector per tensor expert (dimensions 2 and 3); that vector is
reused for every row in the expert, as in b13726 `imatrix_for_row'.  When
source and target types match, return the original payload bytes."
  (let* ((source-name (plist-get tensor :type))
         (source (nl-llm-ggml-type source-name))
         (target (nl-llm-ggml-type target-type))
         (source-symbol (intern (plist-get source :name)))
         (target-symbol (intern (plist-get target :name)))
         (dimensions (plist-get tensor :dimensions))
         (row-elements (car dimensions))
         (elements (plist-get tensor :elements))
         (rows-per-expert (or (cadr dimensions) 1))
         (experts (* (or (nth 2 dimensions) 1)
                     (or (nth 3 dimensions) 1)))
         (imatrix-size (* row-elements experts))
         (imatrix
          (if (and imatrix (not (eq source-symbol target-symbol))
                   (sequencep imatrix) (/= (length imatrix) imatrix-size)
                   (member (plist-get tensor :name)
                           '("token_embd.weight" "per_layer_token_embd.weight")))
              nil imatrix))
         (rows (/ elements row-elements)))
    (unless (and (integerp elements) (> elements 0)
                 (= (% elements row-elements) 0)
                 (or (eq source-symbol target-symbol) (null imatrix)
                     (and (sequencep imatrix)
                          (= (length imatrix) imatrix-size))))
      (error "Invalid GGUF tensor conversion arguments for %s"
             (plist-get tensor :name)))
    (if (eq source-symbol target-symbol)
        (nl-llm-quantize-read-gguf-tensor-range
         directory tensor 0 (plist-get tensor :byte-size))
      (let* ((source-block (plist-get source :block))
             (source-bytes (plist-get source :bytes))
             (target-block (plist-get target :block))
             (target-bytes (plist-get target :bytes)))
        (unless (and (= (% row-elements source-block) 0)
                     (= (% row-elements target-block) 0))
          (error "GGUF row width is not aligned for %s -> %s"
                 source-symbol target-symbol))
        (let ((input-size (* (/ row-elements source-block) source-bytes))
              (expected-size (* (/ row-elements target-block) target-bytes)))
          (let ((row-strings
                 (nl-llm-quantize--gguf-map-row-ranges
                  rows threads
                  (lambda (first-row count)
                    (nl-llm-quantize--gguf-convert-row-range
                     directory tensor source-symbol target-symbol imatrix
                     row-elements rows-per-expert input-size expected-size
                     first-row count)))))
            (unless (= (length row-strings) rows)
              (error "GGUF row worker count mismatch for %s"
                     (plist-get tensor :name)))
            (with-temp-buffer
          (set-buffer-multibyte nil)
              (dolist (encoded row-strings) (insert encoded))
              (buffer-substring-no-properties (point-min) (point-max)))))))))

(defun nl-llm-quantize--gguf-rows-per-slab
    (nrows max-buffer-size bytes-per-row)
  "Return b13726's slab row count for NROWS and the given byte sizes."
  (unless (and (integerp nrows) (> nrows 0)
               (integerp max-buffer-size) (> max-buffer-size 0)
               (integerp bytes-per-row) (> bytes-per-row 0))
    (error "Invalid GGUF slab dimensions"))
  (max 1 (min nrows (/ max-buffer-size bytes-per-row))))

(defun nl-llm-quantize-convert-gguf-tensor-to-file
    (directory tensor target-type file &optional imatrix max-buffer-size threads)
  "Convert TENSOR in DIRECTORY to TARGET-TYPE and append it to FILE by slabs.
MAX-BUFFER-SIZE is the b13726 byte cap; when omitted, use its 8192 MiB
default.  Each slab contains as many whole rows as fit the source, target,
and optional decode buffer sizes."
  (let* ((source-name (plist-get tensor :type))
         (source (nl-llm-ggml-type source-name))
         (target (nl-llm-ggml-type target-type))
         (source-symbol (intern (plist-get source :name)))
         (target-symbol (intern (plist-get target :name)))
         (dimensions (plist-get tensor :dimensions))
         (row-elements (car dimensions))
         (elements (plist-get tensor :elements))
         (rows-per-expert (or (cadr dimensions) 1))
         (experts (* (or (nth 2 dimensions) 1)
                     (or (nth 3 dimensions) 1)))
         (imatrix-size (* row-elements experts))
         (imatrix
          (if (and imatrix (not (eq source-symbol target-symbol))
                   (sequencep imatrix) (/= (length imatrix) imatrix-size)
                   (member (plist-get tensor :name)
                           '("token_embd.weight" "per_layer_token_embd.weight")))
              nil imatrix))
         (max-buffer-size (or max-buffer-size (* 8192 1024 1024)))
         (rows (/ elements row-elements)))
    (unless (and (integerp elements) (> elements 0)
                 (= (% elements row-elements) 0)
                 (or (eq source-symbol target-symbol) (null imatrix)
                     (and (sequencep imatrix)
                          (= (length imatrix) imatrix-size))))
      (error "Invalid GGUF tensor conversion arguments for %s"
             (plist-get tensor :name)))
    (if (eq source-symbol target-symbol)
        (let* ((row-size (* (/ row-elements (plist-get source :block))
                            (plist-get source :bytes)))
               (rows-per-slab
                (nl-llm-quantize--gguf-rows-per-slab
                 rows max-buffer-size row-size))
               (total (plist-get tensor :byte-size))
               (row 0))
          (while (< row rows)
            (let* ((count-rows (min rows-per-slab (- rows row)))
                   (count (* count-rows row-size)))
              (nl-llm-quantize--gguf-write-bytes
               file (nl-llm-quantize-read-gguf-tensor-range
                     directory tensor (* row row-size) count) t)
              (setq row (+ row count-rows))))
          total)
      (let* ((source-block (plist-get source :block))
             (source-bytes (plist-get source :bytes))
             (target-block (plist-get target :block))
             (target-bytes (plist-get target :bytes))
             (source-row-size (* (/ row-elements source-block) source-bytes))
             (target-row-size (* (/ row-elements target-block) target-bytes))
             (bytes-per-row (+ source-row-size target-row-size
                               (if (eq source-symbol 'f32) 0
                                 (* row-elements 4))))
             (rows-per-slab
              (nl-llm-quantize--gguf-rows-per-slab
               rows max-buffer-size bytes-per-row))
             (output-size (* (/ elements target-block) target-bytes))
             (row 0))
        (unless (and (= (% row-elements source-block) 0)
                     (= (% row-elements target-block) 0))
          (error "GGUF row width is not aligned for %s -> %s"
                 source-symbol target-symbol))
        (while (< row rows)
          (let* ((count-rows (min rows-per-slab (- rows row)))
                 (row-strings
                  (nl-llm-quantize--gguf-map-row-ranges
                   count-rows threads
                   (lambda (first-row count)
                     (nl-llm-quantize--gguf-convert-row-range
                      directory tensor source-symbol target-symbol imatrix
                      row-elements rows-per-expert source-row-size
                      target-row-size (+ row first-row) count)))))
            (unless (= (length row-strings) count-rows)
              (error "GGUF row worker count mismatch for %s"
                     (plist-get tensor :name)))
            (dolist (encoded row-strings)
              (nl-llm-quantize--gguf-write-bytes file encoded t))
            (setq row (+ row count-rows))))
        output-size))))

(defun nl-llm-quantize--gguf-pack-uint (value width)
  "Encode unsigned VALUE in WIDTH little-endian bytes."
  (unless (and (integerp value) (>= value 0) (< value (ash 1 (* 8 width))))
    (error "GGUF integer %S does not fit in %d bytes" value width))
  (let ((bytes (make-string width 0)) (i 0))
    (while (< i width)
      (aset bytes i (logand value 255))
      (setq value (ash value -8) i (1+ i)))
    (encode-coding-string bytes 'binary)))

(defun nl-llm-quantize--gguf-pack-string (value)
  "Encode VALUE as a GGUF length-prefixed UTF-8 string."
  (unless (stringp value) (error "GGUF string value must be a string"))
  (let ((encoded (encode-coding-string
                  (encode-coding-string value 'utf-8-unix) 'binary)))
    (concat (nl-llm-quantize--gguf-pack-uint (length encoded) 8) encoded)))

(defun nl-llm-quantize--float-to-f64-bits (value)
  "Return finite float VALUE as its IEEE binary64 bit pattern."
  (unless (and (numberp value) (= value value))
    (error "GGUF float64 must be finite: %S" value))
  (let ((negative (< value 0.0)))
    (if (= value 0.0)
        (if (string-prefix-p "-" (format "%s" value)) (ash 1 63) 0)
      (let* ((magnitude (abs value))
             (exponent (floor (log magnitude 2.0)))
             (fraction
              (if (< exponent -1022)
                  (round (ldexp magnitude 1074))
                (round (* (- (/ magnitude (expt 2.0 exponent)) 1.0)
                          4503599627370496.0))))
             (bits nil))
        (when (and (>= exponent -1022) (>= fraction (ash 1 52)))
          (setq fraction 0 exponent (1+ exponent)))
        (when (> exponent 1023)
          (error "GGUF float64 is outside finite range: %S" value))
        (if (< exponent -1022)
            (setq bits fraction)
          (setq bits (logior (ash (+ exponent 1023) 52) fraction)))
        (if negative (logior bits (ash 1 63)) bits)))))

(defun nl-llm-quantize--gguf-pack-value (type value)
  "Encode metadata VALUE of GGUF metadata TYPE."
  (let ((width (and (<= 0 type 12)
                    (aref [1 1 2 2 4 4 4 1 nil nil 8 8 8] type))))
    (cond
     ((= type 8) (nl-llm-quantize--gguf-pack-string value))
     ((= type 9)
      (let ((element-type (plist-get value :array-type))
            (items (plist-get value :items)))
        (unless (and (integerp element-type) (<= 0 element-type 12)
                     (/= element-type 9) (listp items))
          (error "Invalid GGUF metadata array %S" value))
        (concat (nl-llm-quantize--gguf-pack-uint element-type 4)
                (nl-llm-quantize--gguf-pack-uint (length items) 8)
                (mapconcat (lambda (item)
                             (nl-llm-quantize--gguf-pack-value element-type item))
                           items ""))))
     ((and width (= type 6))
      (nl-llm-quantize--gguf-pack-uint
       (nl-llm-ggml--float-to-f32-bits value) 4))
     ((and width (= type 12))
      (nl-llm-quantize--gguf-pack-uint
       (nl-llm-quantize--float-to-f64-bits value) 8))
     ((and width (= type 7))
      (unless (memq value '(nil t)) (error "Invalid GGUF boolean %S" value))
      (nl-llm-quantize--gguf-pack-uint (if value 1 0) 1))
     (width
      (unless (integerp value) (error "Invalid GGUF integer value %S" value))
      (let* ((bits (* width 8))
             (signed (memq type '(1 3 5 11)))
             (minimum (if signed (- (ash 1 (1- bits))) 0))
             (maximum (if signed (1- (ash 1 (1- bits)))
                        (1- (ash 1 bits)))))
        (unless (and (<= minimum value) (<= value maximum))
          (error "GGUF integer %S is outside the type-%d range" value type))
        (nl-llm-quantize--gguf-pack-uint
         (if (< value 0) (+ value (ash 1 bits)) value) width)))
     (t (error "Invalid GGUF metadata type %S" type)))))

(defun nl-llm-quantize--gguf-metadata-with-overrides (metadata overrides)
  "Return METADATA with OVERRIDES applied in place or appended.
Each override is a (KEY :type TYPE :value VALUE) entry."
  (let ((table (make-hash-table :test 'equal))
        (used (make-hash-table :test 'equal)) (result nil))
    (dolist (entry overrides)
      (unless (and (consp entry) (stringp (car entry))
                   (listp (cdr entry)) (plist-member (cdr entry) :type)
                   (plist-member (cdr entry) :value)
                   (integerp (plist-get (cdr entry) :type))
                   (<= 0 (plist-get (cdr entry) :type) 12)
                   (not (gethash (car entry) table)))
        (error "Invalid or duplicate GGUF metadata override %S" entry))
      (puthash (car entry) (cdr entry) table))
    (dolist (entry metadata)
      (let ((override (gethash (car entry) table)))
        (if override
            (progn
              (push (cons (car entry)
                          (list :type (plist-get override :type)
                                :value (plist-get override :value)))
                    result)
              (puthash (car entry) t used))
          (push entry result))))
    (setq result (nreverse result))
    (dolist (entry overrides)
      (unless (gethash (car entry) used)
        (setq result (append result (list (cons (car entry) (cdr entry)))))))
    result))

(defun nl-llm-quantize--gguf-pack-directory (directory tensor-records)
  "Encode DIRECTORY with output TENSOR-RECORDS into a GGUF header string."
  (let* ((metadata (plist-get directory :metadata))
         (version (plist-get directory :version))
         (alignment (plist-get directory :alignment))
         (tensors (plist-get directory :tensors))
         (header nil))
    (setq header (concat "GGUF" (nl-llm-quantize--gguf-pack-uint version 4)
                         (nl-llm-quantize--gguf-pack-uint (length tensors) 8)
                         (nl-llm-quantize--gguf-pack-uint (length metadata) 8)))
    (dolist (entry metadata)
      (let ((raw (plist-get (cdr entry) :raw)))
        (setq header
              (concat header
                      (or raw
                          (concat
                           (nl-llm-quantize--gguf-pack-string (car entry))
                           (nl-llm-quantize--gguf-pack-uint
                            (plist-get (cdr entry) :type) 4)
                           (nl-llm-quantize--gguf-pack-value
                            (plist-get (cdr entry) :type)
                            (plist-get (cdr entry) :value))))))))
    (dolist (record tensor-records)
      (let ((tensor (plist-get record :source))
            (type-id (plist-get record :type-id))
            (offset (plist-get record :output-offset)))
        (setq header
              (concat header
                      (nl-llm-quantize--gguf-pack-string
                       (plist-get tensor :name))
                      (nl-llm-quantize--gguf-pack-uint
                       (length (plist-get tensor :dimensions)) 4)))
        (dolist (dimension (plist-get tensor :dimensions))
          (setq header (concat header
                               (nl-llm-quantize--gguf-pack-uint dimension 8))))
        (setq header
              (concat header (nl-llm-quantize--gguf-pack-uint type-id 4)
                      (nl-llm-quantize--gguf-pack-uint offset 8)))))
    (let ((data-start
           (if tensors
               (* (/ (+ (length header) (1- alignment)) alignment) alignment)
             (length header))))
      (list :bytes header :data-start data-start))))

(defun nl-llm-quantize--gguf-write-bytes (file bytes append)
  "Write unibyte BYTES to FILE, replacing it unless APPEND is non-nil."
  (let ((coding-system-for-write 'binary))
    (write-region bytes nil file append 'silent)))

(defun nl-llm-quantize-write-gguf (directory output replacements
                                              &optional metadata-overrides)
  "Write DIRECTORY to OUTPUT, replacing payloads named by REPLACEMENTS.
DIRECTORY is returned by `nl-llm-quantize-read-gguf-directory'. REPLACEMENTS
is an alist of tensor name to plists containing :type and either exact
unibyte :bytes or a :stream callback that appends the payload to a file.
Optional METADATA-OVERRIDES is an alist of key to plists containing :type and
:value; existing entries keep their position and new keys are appended.
Tensors without replacements are copied from the source in bounded chunks.
Return the output's parsed GGUF directory after atomically installing it."
  (let* ((alignment (plist-get directory :alignment))
         (tensors (plist-get directory :tensors))
         (offset 0) (records nil) (temporary nil)
         (replacement-table (make-hash-table :test 'equal))
         (used-replacements (make-hash-table :test 'equal))
         (write-directory (copy-sequence directory)))
    (unless (and (stringp (plist-get directory :path))
                 (stringp output) (listp replacements)
                 (or (null metadata-overrides) (listp metadata-overrides))
                 (integerp alignment) (> alignment 0)
                 (= (logand alignment (1- alignment)) 0))
      (error "Invalid GGUF writer arguments"))
    (setq write-directory
          (plist-put write-directory :metadata
                     (nl-llm-quantize--gguf-metadata-with-overrides
                      (plist-get directory :metadata) metadata-overrides)))
    (setq alignment
          (or (nl-llm-quantize--gguf-get
               (plist-get write-directory :metadata) "general.alignment") 32))
    (unless (and (= (or (nl-llm-quantize--gguf-type
                        (plist-get write-directory :metadata) "general.alignment") 4)
                    4)
                 (integerp alignment) (> alignment 0)
                 (= (logand alignment (1- alignment)) 0))
      (error "GGUF output alignment must be a positive power-of-two UINT32"))
    (setq write-directory (plist-put write-directory :alignment alignment))
    (dolist (entry replacements)
      (unless (and (consp entry) (stringp (car entry))
                   (listp (cdr entry)) (plist-member (cdr entry) :type)
                   (or (and (plist-member (cdr entry) :bytes)
                            (stringp (plist-get (cdr entry) :bytes)))
                       (and (plist-member (cdr entry) :stream)
                            (functionp (plist-get (cdr entry) :stream))))
                   (not (gethash (car entry) replacement-table)))
        (error "Invalid or duplicate GGUF tensor replacement %S" entry))
      (puthash (car entry) (cdr entry) replacement-table))
    (dolist (tensor tensors)
      (let* ((name (plist-get tensor :name))
             (replacement (gethash name replacement-table))
             (type (if replacement
                       (plist-get (nl-llm-ggml-type (plist-get replacement :type))
                                  :name)
                     (symbol-name (plist-get tensor :type))))
             (type (intern type))
             (description (nl-llm-ggml-type type))
             (block (plist-get description :block))
             (bytes-per-block (plist-get description :bytes))
             (dimensions (plist-get tensor :dimensions))
             (elements (plist-get tensor :elements))
             (payload (and replacement (plist-get replacement :bytes)))
             (stream (and replacement (plist-get replacement :stream)))
             (byte-size (* (/ elements block) bytes-per-block))
             (type-id (car (rassq type nl-llm-ggml--enum-names))))
        (unless (and type-id (= (% (car dimensions) block) 0)
                     (or (not replacement)
                         (and (if stream (functionp stream) (stringp payload))
                              (or stream (= (length payload) byte-size)))))
          (error "Invalid GGUF replacement for tensor %s" name))
        (push (list :source tensor :replacement replacement :type type
                    :type-id type-id :byte-size byte-size :output-offset offset)
              records)
        (when replacement (puthash name t used-replacements))
        (setq offset (* (/ (+ offset byte-size (1- alignment)) alignment)
                        alignment))))
    (unless (= (hash-table-count replacement-table)
               (hash-table-count used-replacements))
      (error "GGUF replacement names a tensor absent from the directory"))
    (setq records (nreverse records))
    (let* ((packed (nl-llm-quantize--gguf-pack-directory write-directory records))
           (header (plist-get packed :bytes))
           (data-start (plist-get packed :data-start)))
      (setq temporary (make-temp-file (concat output ".gguf-tmp-")))
      (unwind-protect
          (progn
            (nl-llm-quantize--gguf-write-bytes temporary header nil)
            (when (> data-start (length header))
              (nl-llm-quantize--gguf-write-bytes
               temporary (make-string (- data-start (length header)) 0) t))
            (dolist (record records)
              (let* ((replacement (plist-get record :replacement))
                     (tensor (plist-get record :source))
                     (byte-size (plist-get record :byte-size)))
                (if replacement
                    (if (plist-get replacement :stream)
                        (let ((stream-size
                               (funcall (plist-get replacement :stream) temporary)))
                          (unless (= stream-size byte-size)
                          (error "GGUF replacement stream returned wrong size for %s: %S, expected %d"
                                 (plist-get tensor :name) stream-size byte-size)))
                      (nl-llm-quantize--gguf-write-bytes
                       temporary (plist-get replacement :bytes) t))
                  (let ((position 0))
                    (while (< position byte-size)
                      (let ((count (min 1048576 (- byte-size position))))
                        (nl-llm-quantize--gguf-write-bytes
                         temporary
                         (nl-llm-quantize-read-gguf-tensor-range
                          directory tensor position count)
                         t)
                        (setq position (+ position count))))))
                (let* ((end (+ (plist-get record :output-offset) byte-size))
                       (padded (* (/ (+ end (1- alignment)) alignment) alignment))
                       (padding (- padded end)))
                  (when (> padding 0)
                    (nl-llm-quantize--gguf-write-bytes
                     temporary (make-string padding 0) t)))))
            (rename-file temporary output t)
            (setq temporary nil)
            (nl-llm-quantize-read-gguf-directory output))
        (when (and temporary (file-exists-p temporary))
          (delete-file temporary))))))

(defun nl-llm-quantize--write-gguf-split-output
    (directory output replacements metadata-overrides)
  "Write DIRECTORY as b13726 split output files under OUTPUT.
DIRECTORY may have `:source-split-count' and tensors tagged with
`:source-shard'. Each shard is written atomically with global split metadata."
  (unless (and (stringp output) (listp replacements))
    (error "Invalid split GGUF output arguments"))
  (let* ((source-indices (delq nil
                               (mapcar (lambda (tensor)
                                         (plist-get tensor :source-shard))
                                       (plist-get directory :tensors))))
         (count (if source-indices (1+ (apply #'max source-indices)) 1))
         (prefix (if (string-match-p (regexp-quote ".gguf") output)
                     (substring output 0 (max 0 (- (length output) 5)))
                   output))
         (all-tensors (plist-get directory :tensors))
         (first nil) (paths nil))
    (unless (and (integerp count) (> count 0) (<= count 65535))
      (error "Invalid GGUF output split count"))
    (dotimes (index count)
      (let* ((tensors
              (if (= count 1) all-tensors
                (cl-remove-if-not
                 (lambda (tensor) (= (or (plist-get tensor :source-shard) -1) index))
                 all-tensors)))
             (names (mapcar (lambda (tensor) (plist-get tensor :name)) tensors))
             (shard-directory (plist-put (copy-sequence directory) :tensors tensors))
             (shard-replacements
              (cl-remove-if-not (lambda (entry) (member (car entry) names))
                                replacements))
             (shard-overrides
              (append metadata-overrides
                      (if (= count 1) nil
                        (list (cons "split.no" (list :type 2 :value index))
                              (cons "split.count" (list :type 2 :value count))
                              (cons "split.tensors.count"
                                    (list :type 5 :value (length all-tensors)))))))
             (path (nl-llm-quantize--split-path prefix index count))
             (written (nl-llm-quantize-write-gguf
                       shard-directory path shard-replacements shard-overrides)))
        (unless first (setq first written))
        (push path paths)))
    (setq first (plist-put first :paths (nreverse paths)))
    first))

(defun nl-llm-quantize--gguf-mix-context (directory options imatrices)
  "Build model mix context from DIRECTORY, then apply OPTIONS overrides."
  (let* ((metadata (plist-get directory :metadata))
         (given (copy-sequence (plist-get options :mix-context)))
         (architecture (or (plist-get given :architecture)
                           (nl-llm-quantize--gguf-get
                            metadata "general.architecture")))
         (prefix (and architecture
                      (concat (if (symbolp architecture)
                                  (symbol-name architecture) architecture) ".")))
         (head-count (and prefix
                          (nl-llm-quantize--gguf-get
                           metadata (concat prefix "attention.head_count"))))
         (head-count-kv (and prefix
                             (nl-llm-quantize--gguf-get
                              metadata (concat prefix "attention.head_count_kv"))))
         (derived
          (list :architecture architecture
                :layer-count (and prefix
                                  (nl-llm-quantize--gguf-get
                                   metadata (concat prefix "block_count")))
                :expert-count (or (and prefix
                                       (nl-llm-quantize--gguf-get
                                        metadata (concat prefix "expert_count"))) 1)
                :gqa-count (if (and (numberp head-count) (numberp head-count-kv)
                                   (> head-count-kv 0))
                               (/ head-count head-count-kv) 0)
                :falcon (and architecture
                             (string= (downcase (if (symbolp architecture)
                                                    (symbol-name architecture)
                                                  architecture)) "falcon"))
                :has-imatrix (and (hash-table-p imatrices)
                                  (> (hash-table-count imatrices) 0))
                :model (nl-llm-quantize--gguf-get metadata "general.name")
                :tied-embeddings
                (or (and prefix
                         (nl-llm-quantize--gguf-get
                          metadata (concat prefix "tie_word_embeddings")))
                    (not (cl-find "output.weight"
                                  (plist-get directory :tensors)
                                  :key (lambda (tensor)
                                         (plist-get tensor :name))
                                  :test #'string=)))))
         (key nil))
    (unless architecture (error "GGUF model lacks general.architecture"))
    (while derived
      (setq key (car derived))
      (unless (plist-member given key)
        (setq given (plist-put given key (cadr derived))))
      (setq derived (cddr derived)))
    given))

(defun nl-llm-quantize-filter-imatrix-weights (weights options)
  "Filter imatrix WEIGHTS using b13726 include/exclude OPTIONS.
WEIGHTS is a tensor-name hash table; each option is a list of literal
substrings. Return a new table and reject simultaneous include/exclude lists,
as `llama-quantize' does."
  (let ((included (plist-get options :included-weights))
        (excluded (plist-get options :excluded-weights))
        (result (make-hash-table :test 'equal)))
    (when (and included excluded)
      (error "Cannot combine --include-weights and --exclude-weights"))
    (maphash
     (lambda (name vector)
       (when (or (and included
                      (cl-some (lambda (needle)
                                 (string-match-p (regexp-quote needle) name))
                               included))
                 (and (not included)
                      (not (and excluded
                                (cl-some (lambda (needle)
                                           (string-match-p (regexp-quote needle) name))
                                         excluded)))))
         (puthash name vector result)))
     weights)
    result))

(defun nl-llm-quantize--gguf-imatrix-for (imatrices tensor-name)
  "Return TENSOR-NAME's importance vector from IMATRICES."
  (cond ((hash-table-p imatrices) (gethash tensor-name imatrices))
        ((listp imatrices) (cdr (assoc tensor-name imatrices)))
        ((null imatrices) nil)
        (t (error "Invalid GGUF importance matrix collection"))))

(defun nl-llm-quantize-read-imatrix-file (file)
  "Read b13726's legacy or modern GGUF importance matrix FILE."
  (unless (stringp file) (error "Importance matrix path must be a string"))
  (let ((magic (with-temp-buffer
                 (set-buffer-multibyte nil)
                 (insert-file-contents-literally file nil 0 4)
                 (buffer-string))))
    (if (string= magic "GGUF")
        (nl-llm-quantize-read-imatrix-gguf file)
      (nl-llm-quantize-read-imatrix-legacy file))))

(defun nl-llm-quantize-imatrix-weight-table (imatrix)
  "Return a tensor-name hash table of normalized quantization weights.
IMATRIX may be a path, a parsed legacy/GGUF reader result, an alist, or a hash
table. Parsed entries are normalized using b13726's legacy or modern rules."
  (let* ((loaded (if (stringp imatrix)
                     (nl-llm-quantize-read-imatrix-file imatrix)
                   imatrix))
         (entries (and (listp loaded) (plist-get loaded :entries)))
         (legacy (and entries
                      (eq (plist-get loaded :format) 'legacy)))
         (weights (make-hash-table :test 'equal)))
    (cond
     (entries
      (dolist (entry entries)
        (unless (and (consp entry) (stringp (car entry)) (listp (cdr entry)))
          (error "Malformed importance matrix entry %S" entry))
        (let* ((name (car entry))
               (normalized
                (nl-llm-quantize-imatrix-normalize-entry (cdr entry) legacy))
               (vector (plist-get normalized :values)))
          (unless (and vector (> (length vector) 0)
                       (not (gethash name weights)))
            (error "Invalid or duplicate importance matrix tensor %s" name))
          (puthash name vector weights))))
     ((hash-table-p loaded)
      (maphash
       (lambda (name vector)
         (unless (and (stringp name) (sequencep vector) (> (length vector) 0))
           (error "Invalid importance matrix tensor %S" name))
         (puthash name vector weights))
       loaded))
     ((listp loaded)
      (dolist (entry loaded)
        (unless (and (consp entry) (stringp (car entry))
                     (sequencep (cdr entry)) (> (length (cdr entry)) 0)
                     (not (gethash (car entry) weights)))
          (error "Invalid or duplicate importance matrix tensor %S" entry))
        (puthash (car entry) (cdr entry) weights)))
     ((null loaded) nil)
     (t (error "Invalid importance matrix collection")))
    weights))

(defun nl-llm-quantize--imatrix-metadata-overrides (imatrix path weights)
  "Return b13726 quantize.imatrix provenance overrides for IMATRIX and PATH."
  (let* ((datasets (and imatrix (plist-get imatrix :datasets)))
         (chunk-count (and imatrix (plist-get imatrix :chunk-count)))
         (entries (and weights (hash-table-count weights)))
         (result nil))
    (when (and path entries (> entries 0))
      (push (cons "quantize.imatrix.file"
                  (list :type 8 :value (file-name-nondirectory path))) result))
    (when (and datasets (stringp (car datasets)))
      (push (cons "quantize.imatrix.dataset"
                  (list :type 8
                        :value (file-name-nondirectory (car datasets)))) result))
    (when (and entries (> entries 0))
      (push (cons "quantize.imatrix.entries_count"
                  (list :type 4 :value entries)) result))
    (when (and (integerp chunk-count) (> chunk-count 0))
      (push (cons "quantize.imatrix.chunks_count"
                  (list :type 4 :value chunk-count)) result))
    (nreverse result)))

(defun nl-llm-quantize--gguf-weight-layer (name)
  "Return the b13726 weight-map layer key for tensor NAME.
Non-layer tensors sort at -1; `blk.N.' names sort by numeric layer."
  (if (and (stringp name)
           (string-match "\\`blk\\.\\([0-9]+\\)\\." name))
      (string-to-number (match-string 1 name))
    -1))

(defun nl-llm-quantize--gguf-weight-order (tensors &optional keep-split)
  "Return TENSORS in b13726 weight-map order, or source order for KEEP-SPLIT."
  (sort (copy-sequence tensors)
        (if keep-split
            (lambda (left right)
              (let ((left-shard (or (plist-get left :source-shard) 0))
                    (right-shard (or (plist-get right :source-shard) 0))
                    (left-offset (or (plist-get left :offset) 0))
                    (right-offset (or (plist-get right :offset) 0)))
                (if (= left-shard right-shard)
                    (< left-offset right-offset)
                  (< left-shard right-shard))))
          (lambda (left right)
            (let ((left-layer
                   (nl-llm-quantize--gguf-weight-layer
                    (plist-get left :name)))
                  (right-layer
                   (nl-llm-quantize--gguf-weight-layer
                    (plist-get right :name))))
              (if (= left-layer right-layer)
                  (string< (plist-get left :name) (plist-get right :name))
                (< left-layer right-layer)))))))

(defun nl-llm-quantize--tensor-requires-imatrix-p (name type ftype)
  "Return whether b13726 requires an imatrix for tensor NAME and TYPE.
The file quantizer adds IQ3_XXS, IQ2_S, and IQ1_M to GGML's low-level rule,
and requires Q2_K only for the Q2_K_S ftype.  It exempts embeddings and output."
  (and (not (memq (nl-llm-quantize-tensor-category name)
                  '(token_embd output)))
       (or (memq type '(iq3_xxs iq2_xxs iq2_xs iq2_s iq1_m iq1_s))
           (and (eq type 'q2_K)
                (string= (upcase (if (symbolp ftype)
                                     (symbol-name ftype) (or ftype "")))
                         "Q2_K_S")))))

(defun nl-llm-quantize-convert-gguf-file
    (directory output ftype &optional overrides options imatrices mapped)
  "Quantize DIRECTORY into OUTPUT using b13726 FTYPE and resolver options.
OVERRIDES is the ordered tensor-type override alist. OPTIONS supplies resolver
flags such as :pure, :only-copy, :quantize-output, :output-tensor-type, and
:mix-context. IMATRICES maps tensor names to one row-width weight vector per
expert (dimensions 2 and 3), reused across that expert's rows as in b13726
`imatrix_for_row'.
The function selects a type for each tensor, converts changed tensors row by
row, writes GGUF output, sets general.file_type, and returns its parsed
directory with :resolved-types attached."
  (let* ((directory
          (let ((copy (copy-sequence directory)))
            (plist-put
             copy :tensors
             (mapcar
              (lambda (tensor)
                (let ((tensor-copy (copy-sequence tensor)))
                  (plist-put
                   tensor-copy :dimensions
                   (append (plist-get tensor :dimensions)
                           (make-list
                            (- 4 (length (plist-get tensor :dimensions))) 1)))))
              (nl-llm-quantize--gguf-weight-order
               (plist-get directory :tensors)
               (plist-get options :keep-split))))))
         (ftype-info
          (nl-llm-quantize-parse-ftype
           (if (symbolp ftype) (symbol-name ftype) ftype)))
         (default-type (plist-get ftype-info :base-type))
         (resolved-options (copy-sequence options))
         (imatrix-path (and (stringp imatrices) imatrices))
         (imatrix-info
          (cond (imatrix-path (nl-llm-quantize-read-imatrix-file imatrix-path))
                ((and (listp imatrices) (plist-member imatrices :entries)) imatrices)))
         (imatrix-weights
          (and imatrices
               (nl-llm-quantize-imatrix-weight-table
                (or imatrix-info imatrices))))
         (imatrix-weights
          (and imatrix-weights
               (nl-llm-quantize-filter-imatrix-weights
                imatrix-weights options)))
         (imatrix-weights
          (and imatrix-weights
               (nl-llm-quantize--target-remap-side-data
                directory imatrix-weights mapped)))
         (context (nl-llm-quantize--gguf-mix-context
                   directory options imatrix-weights))
         (tensor-list nil) (resolved nil) (replacements nil))
    (unless (and (stringp (plist-get directory :path))
                 (or (stringp output) (plist-get options :dry-run))
                 (listp options) (or (null overrides) (listp overrides)))
      (error "Invalid GGUF quantization arguments"))
    (setq resolved-options (plist-put resolved-options :ftype
                                      (plist-get ftype-info :name))
          resolved-options (plist-put resolved-options :mix-context context))
    (dolist (tensor (plist-get directory :tensors))
      (let ((dimensions (plist-get tensor :dimensions)))
        (push (list :name (plist-get tensor :name)
                    :category (nl-llm-quantize-tensor-category
                               (plist-get tensor :name))
                    :source-type (plist-get tensor :type)
                    :default-type default-type
                    :columns (car dimensions)
                    :allows-quantization
                    (nl-llm-quantize-tensor-allows-quantization
                     (plist-get tensor :name) (length dimensions)
                     (plist-get context :architecture)
                     (plist-get options :only-copy)
                    (if (plist-member options :quantize-output)
                        (plist-get options :quantize-output) t)
                     (or (plist-get options :position-embedding-name)
                         (plist-get context :position-embedding-name))
                     (or (plist-get options :token-types-name)
                         (plist-get context :token-types-name))))
              tensor-list)))
    (setq resolved
          (nl-llm-quantize-resolve-tensor-list
           (nreverse tensor-list) (or overrides nil) resolved-options))
    (when (plist-get options :target-selections)
      (unless (or (plist-get options :target-active)
                  (and (numberp (plist-get options :target-bpw))
                       (/= (plist-get options :target-bpw) -1.0))
                  (and (numberp (plist-get options :target-size))
                       (/= (plist-get options :target-size) -1)))
        (error ":target-selections requires active target sizing"))
      (setq resolved
            (nl-llm-quantize-target-apply-selections
             resolved (plist-get options :target-selections)))
      (dolist (selection (plist-get options :target-selections))
        (let* ((name (plist-get selection :name))
               (tensor (cl-find name (plist-get directory :tensors)
                                :key (lambda (item) (plist-get item :name))
                                :test #'string=))
               (type (intern (downcase
                              (plist-get
                               (nl-llm-ggml-type (plist-get selection :type))
                               :name)))))
          (unless tensor
            (error "Target plan selected unknown tensor %s" name))
          (unless (nl-llm-quantize-tensor-allows-quantization
                   name (length (plist-get tensor :dimensions))
                   (plist-get context :architecture)
                   (plist-get options :only-copy)
                   (if (plist-member options :quantize-output)
                       (plist-get options :quantize-output) t)
                   (or (plist-get options :position-embedding-name)
                       (plist-get context :position-embedding-name))
                   (or (plist-get options :token-types-name)
                       (plist-get context :token-types-name)))
            (error "Target plan selected non-quantizable tensor %s" name))
          (unless (eq type
                      (nl-llm-quantize-compatible-type-for
                       type (car (plist-get tensor :dimensions))))
            (error "Target plan selected incompatible type %s for %s"
                   type name)))))
    (unless imatrices
      (cl-loop for tensor in (plist-get directory :tensors)
               for choice in resolved
               for source-type = (plist-get tensor :type)
               for target-type = (plist-get choice :type)
               when (and (not (eq source-type target-type))
                         (nl-llm-quantize--tensor-requires-imatrix-p
                          (plist-get tensor :name) target-type
                          (plist-get ftype-info :name)))
               do (error "This quantization requires an importance matrix: %s (%s)"
                         (plist-get tensor :name) target-type)))
    (cl-loop for tensor in (plist-get directory :tensors)
             for choice in resolved
             for name = (plist-get tensor :name)
             for source-type = (plist-get tensor :type)
             for target-type = (plist-get choice :type)
             unless (eq source-type target-type)
             do
             (when (memq target-type '(f8_e4m3 nvfp4))
               (error "Cannot quantize %s to %s without an external scale"
                      name target-type))
             (let* ((weights
                     (nl-llm-quantize--gguf-imatrix-for imatrix-weights name))
                    (dimensions (plist-get tensor :dimensions))
                    (source-type (plist-get tensor :type))
                    (expected-imatrix-size
                     (* (car dimensions) (or (nth 2 dimensions) 1)
                        (or (nth 3 dimensions) 1)))
                    (streamer
                     (let ((stream-tensor tensor)
                           (stream-target-type target-type)
                           (stream-weights weights)
                           (stream-max-buffer-size
                            (plist-get options :max-buffer-size))
                           (stream-threads (plist-get options :threads)))
                       (lambda (file)
                         (nl-llm-quantize-convert-gguf-tensor-to-file
                          directory stream-tensor stream-target-type file
                          stream-weights stream-max-buffer-size
                          stream-threads)))))
               (when (and (> (plist-get (nl-llm-ggml-type source-type) :block) 1)
                          (not (plist-get options :allow-requantize)))
                 (error "Requantizing from type %s is disabled"
                        (plist-get (nl-llm-ggml-type source-type) :name)))
               (when (and weights (/= (length weights) expected-imatrix-size))
                 (if (member name
                             '("token_embd.weight"
                               "per_layer_token_embd.weight"))
                     (setq weights nil)
                   (error "Importance matrix length mismatch for %s: %d versus %d"
                          name (length weights) expected-imatrix-size)))
               (push (cons name
                           (if (and (plist-member options :max-buffer-size)
                                    (not (plist-get options :dry-run)))
                               (list :type target-type
                                     :stream streamer)
                             (list :type target-type
                                   :bytes
                                   (nl-llm-quantize-convert-gguf-tensor
                                    directory tensor target-type weights
                                    (plist-get options :threads)))))
                     replacements)))
    (setq directory
          (plist-put
           (copy-sequence directory) :metadata
           (cl-remove-if
            (lambda (entry)
              (member (car entry)
                      '("split.no" "split.count" "split.tensors.count")) )
            (plist-get directory :metadata))))
    (let* ((metadata-overrides
            (cl-remove-if
             (lambda (entry)
               (member (car entry)
                       '("general.file_type" "general.quantization_version"
                         "quantize.imatrix.file"
                         "quantize.imatrix.dataset" "quantize.imatrix.entries_count"
                         "quantize.imatrix.chunks_count" "split.no"
                         "split.count" "split.tensors.count")))
             (or (plist-get options :metadata-overrides) nil)))
           (metadata-overrides
            (append
             (list (cons "general.quantization_version"
                         (list :type 4 :value 2))
                   (cons "general.file_type"
                         (list :type 4 :value (plist-get ftype-info :id))))
             metadata-overrides
             (nl-llm-quantize--imatrix-metadata-overrides
              imatrix-info imatrix-path imatrix-weights)))
           (write-directory
            (let ((copy (copy-sequence directory)))
              (plist-put
               copy :metadata
               (cl-remove-if
                (lambda (entry) (assoc (car entry) metadata-overrides))
                (plist-get directory :metadata)))))
           (replacements (nreverse replacements))
           (result
            (if (plist-get options :dry-run)
                (list :path output :dry-run t
                      :payload-bytes
                      (cl-loop for tensor in (plist-get directory :tensors)
                               for replacement = (assoc (plist-get tensor :name)
                                                        replacements)
                               sum (if replacement
                                       (let* ((target
                                               (nl-llm-ggml-type
                                                (plist-get (cdr replacement) :type)))
                                              (elements (plist-get tensor :elements)))
                                         (* (/ elements (plist-get target :block))
                                            (plist-get target :bytes)))
                                     (plist-get tensor :byte-size)))
                      :replacements replacements
                      :metadata-overrides metadata-overrides)
              (if (plist-get options :keep-split)
                  (nl-llm-quantize--write-gguf-split-output
                   write-directory output replacements metadata-overrides)
                (nl-llm-quantize-write-gguf
                 write-directory output replacements metadata-overrides)))))
      (plist-put result :resolved-types resolved))))

(defun nl-llm-quantize-prune-gguf-directory (directory prune-layers)
  "Return :directory, :layer-map, and :block-count after PRUNE-LAYERS.
This ports b13726 `remap_layer': matching `blk.N.' tensors are removed or
renamed, with the replacement IDs assigned as source tensors are visited."
  (unless (and (listp directory) (listp prune-layers)
               (cl-every (lambda (id) (and (integerp id) (>= id 0))) prune-layers))
    (error "Invalid GGUF layer-pruning request"))
  (setq prune-layers
        (sort (cl-delete-duplicates (copy-sequence prune-layers) :test #'=) #'<))
  (if (null prune-layers)
      (list :directory directory :layer-map nil :block-count nil)
    (let ((mapped (make-hash-table :test 'eql))
          (next-id 0) (kept nil))
      (dolist (tensor (plist-get directory :tensors))
        (let ((name (plist-get tensor :name)))
          (if (not (and (stringp name) (string-match "blk\\.\\([0-9]+\\)\\." name)))
              (push tensor kept)
            (let* ((block (string-to-number (match-string 1 name)))
                   (existing (gethash block mapped :unmapped)))
              (when (eq existing :unmapped)
                (setq existing
                      (cond ((memq block prune-layers) "")
                            ((< block (car prune-layers))
                             (setq next-id (1+ block))
                             (number-to-string block))
                            (t (prog1 (number-to-string next-id)
                                 (setq next-id (1+ next-id))))))
                (puthash block existing mapped))
              (unless (string= existing "")
                (let ((renamed (copy-sequence tensor)))
                  (setq renamed
                        (plist-put renamed :name
                                   (concat (substring name 0 (match-beginning 1))
                                           existing
                                           (substring name (match-end 1)))))
                  (push renamed kept)))))))
      (let* ((copy (copy-sequence directory))
             (layer-map nil)
             (metadata (plist-get directory :metadata))
             (block-key
              (or (car (cl-find-if
                        (lambda (entry)
                          (string-match-p "\\.block_count\\'" (car entry)))
                        metadata))
                  (let ((architecture
                         (nl-llm-quantize--gguf-get metadata "general.architecture")))
                    (and (stringp architecture)
                         (concat architecture ".block_count")))))
             (key-overrides nil))
        (maphash (lambda (key value) (push (cons key value) layer-map)) mapped)
        (setq layer-map (sort layer-map (lambda (a b) (< (car a) (car b)))))
        (setq copy (plist-put copy :tensors (nreverse kept)))
        (when block-key
          (setq key-overrides
                (list (cons block-key (list :type 4 :value next-id)))))
        (list :directory copy :layer-map layer-map :block-count next-id
              :metadata-overrides key-overrides)))))

(defun nl-llm-quantize-gguf-file
    (input output ftype &optional overrides options imatrices)
  "Quantize GGUF INPUT into OUTPUT using b13726 FTYPE and OPTIONS.
INPUT is a GGUF path or an already-read tensor directory. OVERRIDES is an
ordered regex/type alist or a tensor-type-file path. IMATRICES is a path,
parsed imatrix, or tensor-name weight map. When target BPW or size is active
and OPTIONS does not already contain :target-selections, build a model-level
plan and feed its named choices to the GGUF converter. OPTIONS may contain
:layer-map for inverse imatrix remapping. Return the output directory with
:resolved-types and, when planned here, :target-plan attached. This is the
top-level Lisp GGUF quantization entry point; it does not spawn a process."
  (unless (and (or (stringp input) (listp input))
               (or (stringp output) (plist-get options :dry-run))
               (listp options))
    (error "Invalid GGUF quantization request"))
  (let* ((original-directory (if (stringp input)
                                 (nl-llm-quantize-read-gguf-model input) input))
         (pruning (nl-llm-quantize-prune-gguf-directory
                   original-directory (or (plist-get options :prune-layers) nil)))
         (directory (plist-get pruning :directory))
         (override-list
          (if (stringp overrides)
              (nl-llm-quantize-parse-tensor-type-file overrides)
            overrides))
         (bpw (plist-get options :target-bpw))
         (size (plist-get options :target-size))
         (target-active
          (or (and (numberp bpw) (/= bpw -1.0))
              (and (numberp size) (/= size -1))))
         (mapped (or (plist-get options :layer-map)
                     (plist-get pruning :layer-map)))
         (conversion-options
          (if (plist-get pruning :metadata-overrides)
              (plist-put (copy-sequence options) :metadata-overrides
                         (append (plist-get options :metadata-overrides)
                                 (plist-get pruning :metadata-overrides)))
            (copy-sequence options)))
         (plan
          (and target-active (not (plist-get options :target-selections))
               (nl-llm-quantize-target-plan-gguf-model
                directory options imatrices
                (plist-get options :pinned-target-tensors) mapped nil
                original-directory)))
         )
    (unless (or (null override-list) (listp override-list))
      (error "Invalid GGUF tensor overrides"))
    (when plan
      (setq conversion-options
            (plist-put conversion-options :target-selections
                       (plist-get plan :target-selections))))
    (let ((converted
           (nl-llm-quantize-convert-gguf-file
            directory output ftype override-list conversion-options
            imatrices mapped)))
      (when plan
        (setq converted (plist-put converted :target-plan plan)))
      (when (plist-get pruning :layer-map)
        (setq converted (plist-put converted :layer-map
                                   (plist-get pruning :layer-map))))
      converted)))

(defun nl-llm-quantize-parse-kv-override (text)
  "Parse one `--override-kv' TEXT as b13726 key/type/value data."
  (unless (stringp text) (error "KV override must be a string"))
  (let ((separator (string-match "=" text)))
    (unless (and separator (< separator 128))
      (error "Malformed KV override %S" text))
    (let ((key (substring text 0 separator))
          (value (substring text (1+ separator))))
      (cond
       ((string-prefix-p "int:" value)
        (setq value (substring value 4))
        (list :key key :type 'int :value
              (if (string-match "^[ \t\n\r]*[+-]?[0-9]+" value)
                  (string-to-number (match-string 0 value)) 0)))
       ((string-prefix-p "float:" value)
        (setq value (substring value 6))
        (list :key key :type 'float
              :value (if (string-match
                          "^[ \t\n\r]*[+-]?\\(?:[0-9]+\\.?[0-9]*\\|\\.[0-9]+\\)\\(?:[eE][+-]?[0-9]+\\)?"
                          value)
                         (string-to-number (match-string 0 value)) 0.0)))
       ((string-prefix-p "bool:" value)
        (setq value (substring value 5))
        (unless (member value '("true" "false"))
          (error "Invalid boolean KV override %S" text))
        (list :key key :type 'bool :value (string= value "true")))
       ((string-prefix-p "str:" value)
        (setq value (substring value 4))
        (when (> (length value) 127)
          (error "KV override string value exceeds 127 characters"))
        (list :key key :type 'str :value value))
       (t (error "Invalid KV override type in %S" text))))))

(defun nl-llm-quantize-parse-command-line (arguments)
  "Parse llama-quantize b13726 ARGUMENTS into a Lisp request plist.
ARGUMENTS is a list of command-line strings excluding argv[0].  Options must
precede positional arguments, matching the source parser.  The result carries
`:input', `:output', `:ftype', `:options', `:overrides', and `:imatrices'.
This function parses and resolves the invocation; it does not launch a
process."
  (unless (and (listp arguments) (cl-every #'stringp arguments))
    (error "Command-line arguments must be a list of strings"))
  (let ((args arguments) (options nil) (overrides nil) (imatrix nil)
        (included nil) (excluded nil) (prune nil) (kv nil) (positionals nil)
        (done nil))
    (cl-labels ((need-value (option)
                  (unless args (error "Missing value for %s" option))
                  (prog1 (car args) (setq args (cdr args))))
                (put (key value)
                  (setq options (plist-put options key value))))
      (while (and args (not done))
        (let ((arg (car args)))
          (setq args (cdr args))
          (if (not (string-prefix-p "--" arg))
              (progn (setq positionals (cons arg positionals) done t))
            (cond
             ((string= arg "--leave-output-tensor") (put :quantize-output nil))
             ((string= arg "--output-tensor-type")
              (put :output-tensor-type
                   (nl-llm-quantize-parse-ggml-type (need-value arg))))
             ((string= arg "--token-embedding-type")
              (put :token-embedding-type
                   (nl-llm-quantize-parse-ggml-type (need-value arg))))
             ((string= arg "--tensor-type")
              (setq overrides (append overrides
                                      (list (nl-llm-quantize-parse-tensor-type
                                             (need-value arg))))))
             ((string= arg "--tensor-type-file")
              (setq overrides
                    (append overrides
                            (nl-llm-quantize-parse-tensor-type-file
                             (need-value arg)))))
             ((string= arg "--target-bpw")
              (put :target-bpw
                   (nl-llm-quantize-parse-target-bpw (need-value arg))))
             ((string= arg "--target-size")
              (put :target-size
                   (nl-llm-quantize-parse-target-size (need-value arg))))
             ((string= arg "--target-exclude")
              (put :target-exclude
                   (nl-llm-quantize-parse-target-exclude (need-value arg))))
             ((string= arg "--target-scoring")
              (put :target-scoring
                   (nl-llm-quantize-parse-target-scoring (need-value arg))))
             ((string= arg "--state-file")
              (if (and args (not (string-prefix-p "-" (car args))))
                  (put :state-file (prog1 (car args) (setq args (cdr args))))
                (put :state-file "")))
             ((string= arg "--prune-layers")
              (let ((parts (split-string (need-value arg) "," nil)))
                (when (null parts) (error "No layer pruning ids provided"))
                (dolist (part parts)
                  (let* ((digits (if (string-match "^[ \t\n\r]*[+-]?[0-9]+" part)
                                     (match-string 0 part) ""))
                         (id (if (string= digits "") -1 (string-to-number digits))))
                    (when (< id 0) (error "Invalid layer id %S" part))
                    (push id prune)))
                (put :prune-layers (cl-delete-duplicates (sort prune #'<)
                                                        :test #'=))))
             ((string= arg "--override-kv")
              (push (nl-llm-quantize-parse-kv-override (need-value arg)) kv))
             ((string= arg "--dry-run") (put :dry-run t))
             ((string= arg "--allow-requantize") (put :allow-requantize t))
             ((string= arg "--pure") (put :pure t))
             ((string= arg "--imatrix") (setq imatrix (need-value arg)))
             ((string= arg "--include-weights") (push (need-value arg) included))
             ((string= arg "--exclude-weights") (push (need-value arg) excluded))
             ((string= arg "--keep-split") (put :keep-split t))
             ((string= arg "--max-buffer-size")
              (let* ((text (need-value arg))
                     (prefix (if (string-match "^[ \t\n\r]*[+-]?[0-9]+" text)
                                 (match-string 0 text) ""))
                     (mib (if (string= prefix "") 0 (string-to-number prefix))))
                (when (<= mib 0) (error "Invalid --max-buffer-size %S" text))
                (put :max-buffer-size (* mib 1024 1024))))
             (t (error "Unknown quantize option %s" arg))))))
      (setq positionals (append (nreverse positionals) args))
      (when (and included excluded)
        (error "Cannot combine --include-weights and --exclude-weights"))
      (when (and (plist-member options :target-bpw)
                 (plist-member options :target-size))
        (error "Cannot combine --target-bpw and --target-size"))
      (when (and (plist-member options :target-scoring)
                 (not (or (plist-member options :target-bpw)
                          (plist-member options :target-size))))
        (error "--target-scoring needs --target-bpw or --target-size"))
      (when (< (length positionals) 2)
        (error "Bad quantize arguments"))
      (let* ((input (nth 0 positionals))
             (second (nth 1 positionals))
             (rest (nthcdr 2 positionals))
             (target-active
              (or (and (numberp (plist-get options :target-bpw))
                       (/= (plist-get options :target-bpw) -1.0))
                  (and (numberp (plist-get options :target-size))
                       (/= (plist-get options :target-size) -1))))
             (direct-ftype (condition-case nil
                               (nl-llm-quantize-parse-ftype second)
                             (error nil)))
             (output nil) (ftype nil) (threads nil))
        (if direct-ftype
            (let* ((chosen direct-ftype)
                   (separator (string-match "[/\\\\][^/\\\\]*\\'" input))
                   (dir (and separator (substring input 0 (1+ separator))))
                   (keep (plist-get options :keep-split)))
              (setq ftype chosen
                    output (concat (or dir "") "ggml-model-"
                                   (plist-get chosen :name)
                                   (if keep "" ".gguf"))))
          (setq output second)
          (when (and (plist-get options :keep-split)
                     (string-match-p "\\.gguf" output))
            (setq output (substring output 0 (max 0 (- (length output) 5)))))
          (setq ftype
                (if target-active
                    (if (plist-member options :target-bpw)
                        (nl-llm-quantize-ftype-for-target-bpw
                         (plist-get options :target-bpw))
                      (nl-llm-quantize-parse-ftype "F16"))
                  (unless rest (error "Missing ftype"))
                  (nl-llm-quantize-parse-ftype (car rest))))
          (when rest (setq rest (cdr rest))))
        (when rest
          (let* ((thread-text (car rest))
                 (prefix (if (string-match "^[ \t\n\r]*[+-]?[0-9]+" thread-text)
                             (match-string 0 thread-text) "")))
            (when (string= prefix "")
              (error "Invalid nthread %S" thread-text))
            (setq threads (string-to-number prefix))))
        (list :input input :output output :ftype ftype
              :options (append options
                               (when included (list :included-weights (nreverse included)))
                               (when excluded (list :excluded-weights (nreverse excluded)))
                               (when prune (list :prune-layers (plist-get options :prune-layers)))
                               (when kv (list :kv-overrides (nreverse kv)))
                               (when threads (list :threads threads)))
              :overrides overrides :imatrix imatrix)))))

(defconst nl-llm-quantize--state-hash-magic #xeabada55cafed00d
  "Fallback b13726 target-state DJB2 hash when the computed value is zero.")

(defun nl-llm-quantize-djb2-hash (raw &optional seed)
  "Hash raw byte string RAW like `llama-quant.cpp`'s DJB2 helper.
SEED defaults to 5381.  RAW must be unibyte; arithmetic wraps modulo 2^64.
The b13726 target-state hash substitutes its HASH_MAGIC when the result is 0."
  (unless (and (stringp raw) (not (multibyte-string-p raw))
               (or (null seed) (and (integerp seed) (>= seed 0)
                                    (< seed (ash 1 64)))))
    (error "Invalid DJB2 hash input"))
  (let ((hash (or seed 5381)) (index 0))
    (while (< index (length raw))
      (setq hash (logand (+ (* hash 33) (aref raw index)) #xffffffffffffffff)
            index (1+ index)))
    (if (= hash 0) nl-llm-quantize--state-hash-magic hash)))

(defun nl-llm-quantize-state-file-name (model-id general-name arch-name
                                             &optional explicit-path)
  "Resolve b13726's checkpoint path from MODEL-ID, names, and EXPLICIT-PATH.
GENERAL-NAME is reduced to its slash-delimited basename and ASCII spaces are
changed to underscores.  Empty general names fall back to ARCH-NAME.  A
nonempty EXPLICIT-PATH overrides the model-derived name; an empty one does not."
  (unless (and (integerp model-id) (>= model-id 0) (< model-id (ash 1 64))
               (or (null general-name) (stringp general-name))
               (stringp arch-name)
               (or (null explicit-path) (stringp explicit-path)))
    (error "Invalid target checkpoint filename arguments"))
  (if (and explicit-path (not (string= explicit-path "")))
      explicit-path
    (let* ((name (or general-name ""))
           (slash (string-match "/[^/]*\\'" name))
           (base (if slash (substring name (1+ slash)) name))
           (base (subst-char-in-string ?\s ?_ base)))
      (format "%s-%016x.bpw_state" (if (string= base "") arch-name base)
              model-id))))

(defun nl-llm-quantize--state-map-items (state key)
  "Return sorted map entries for STATE's KEY, or nil when KEY is absent."
  (when (plist-member state key)
    (let ((items (plist-get state key)))
      (unless (and (listp items)
                   (cl-every (lambda (entry)
                               (and (consp entry) (stringp (car entry))
                                    (stringp (cdr entry))
                                    (not (multibyte-string-p (cdr entry)))
                                    (= (% (length (cdr entry)) 4) 0)))
                             items))
        (error "Invalid raw float-vector map %S" key))
      (sort (copy-sequence items) (lambda (a b) (string< (car a) (car b)))))))

(defun nl-llm-quantize-gguf-model-metadata-bytes (directory)
  "Return the raw `gguf_get_meta_data' representation of DIRECTORY.
DIRECTORY must be a single GGUF directory from
`nl-llm-quantize-read-gguf-directory'.  The result includes the GGUF header,
metadata entries, tensor descriptors, and alignment padding, but no payload."
  (unless (and (listp directory) (listp (plist-get directory :metadata))
               (listp (plist-get directory :tensors))
               (integerp (plist-get directory :version))
               (integerp (plist-get directory :alignment)))
    (error "Invalid GGUF metadata directory"))
  (let* ((records
          (mapcar (lambda (tensor)
                    (list :source tensor
                          :type-id (plist-get tensor :type-id)
                          :output-offset (plist-get tensor :offset)))
                  (plist-get directory :tensors)))
         (packed (nl-llm-quantize--gguf-pack-directory directory records))
         (bytes (plist-get packed :bytes))
         (padding (- (plist-get packed :data-start) (length bytes))))
    (concat bytes (encode-coding-string (make-string padding 0) 'binary))))

(defun nl-llm-quantize-gguf-model-id (directory &optional side-data)
  "Compute the target checkpoint model ID for GGUF DIRECTORY.
SIDE-DATA is an optional plist of the same inputs accepted by
`nl-llm-quantize-model-id' except :metadata.  DIRECTORY must be the parsed
result of `nl-llm-quantize-read-gguf-directory'."
  (unless (and (listp side-data) (not (plist-member side-data :metadata)))
    (error "Invalid GGUF model-ID side data"))
  (nl-llm-quantize-model-id
   (plist-put (copy-sequence side-data) :metadata
              (nl-llm-quantize-gguf-model-metadata-bytes directory))))

(defun nl-llm-quantize--target-f32-map (table)
  "Encode float-vector hash TABLE as model-ID name/raw-byte pairs."
  (when (and (hash-table-p table) (> (hash-table-count table) 0))
    (let (items)
      (maphash
       (lambda (name values)
         (unless (and (stringp name) (vectorp values)
                      (cl-every #'numberp values))
           (error "Invalid target model-ID vector for %S" name))
         (push (cons name
                     (mapconcat
                      (lambda (value)
                        (nl-llm-quantize--gguf-pack-value 6 value))
                      (append values nil) ""))
               items))
       table)
      (nreverse items))))

(defun nl-llm-quantize-gguf-state-model-id
    (directory &optional imatrix options mapped)
  "Compute the b13726 composite checkpoint ID for GGUF DIRECTORY.
IMATRIX is a path or parsed imatrix result; OPTIONS supplies imatrix name
filters and target scoring mode, and MAPPED is the layer remapping alist.
Metadata bytes, normalized values/activations, raw statistics, schema and
active DKL probe rows are assembled in the same form hashed by
`nl-llm-quantize-model-id'."
  (let* ((matrix (if (stringp imatrix)
                     (nl-llm-quantize-read-imatrix-file imatrix) imatrix))
         (matrix-record (and (listp matrix) (plist-member matrix :entries)))
         (weights (and matrix
                       (nl-llm-quantize-filter-imatrix-weights
                        (nl-llm-quantize-imatrix-weight-table matrix) options)))
         (activations
          (and matrix-record
               (nl-llm-quantize-filter-imatrix-weights
                (nl-llm-quantize--target-imatrix-activation-table matrix)
                options)))
         (statistics (make-hash-table :test 'equal))
         (state (list :metadata
                      (nl-llm-quantize-gguf-model-metadata-bytes directory))))
    (when matrix-record
      (dolist (entry (plist-get matrix :entries))
        (let ((values (plist-get (cdr entry) :stats)))
          (when (and (vectorp values) (> (length values) 0))
            (puthash (car entry) values statistics))))
      (setq statistics
            (nl-llm-quantize-filter-imatrix-weights statistics options)))
    (let ((values-data (nl-llm-quantize--target-f32-map weights))
          (activations-data (nl-llm-quantize--target-f32-map activations))
          (statistics-data (nl-llm-quantize--target-f32-map statistics)))
      (when values-data
        (setq state (plist-put state :values-data values-data)))
      (when activations-data
        (setq state (plist-put state :activations-data activations-data)))
      (when statistics-data
        (setq state (plist-put state :statistics-data statistics-data)
              state (plist-put state :stats-schema
                               (plist-get matrix :stats-schema)))))
    (setq state (plist-put state :mapped mapped))
    (let* ((prepared (nl-llm-quantize-prepare-probes
                      (if matrix-record matrix nil) options))
           (probes
            (mapcar
             (lambda (probe)
               (let* ((type (plist-get probe :type))
                      (type-id (car (rassq type nl-llm-ggml--enum-names))))
                 (unless type-id
                   (error "Invalid target model-ID probe type %S" type))
                 (list :name (plist-get probe :tensor)
                       :type-name (symbol-name type)
                       :type-id type-id :dkl (plist-get probe :dkl))))
             (plist-get prepared :probes))))
      (setq state (plist-put state :probe-rows probes)))
    (nl-llm-quantize-model-id state)))

(defun nl-llm-quantize-model-id (state)
  "Compute b13726's target checkpoint model ID from hash inputs in STATE.
STATE has raw unibyte :metadata and optional :values-data, :activations-data,
:statistics-data alists mapping names to raw little-endian f32 vectors,
:stats-schema, :mapped layer mapping, and :probe-rows.  Alist values use the
same bytes consumed by C++; this function does not reinterpret float vectors."
  (let* ((metadata (plist-get state :metadata))
         (hash (if (and (stringp metadata) (not (multibyte-string-p metadata)))
                   (nl-llm-quantize-djb2-hash metadata)
                 (error "Model hash metadata must be raw bytes"))))
    (dolist (key '(:values-data :activations-data :statistics-data))
      (let ((items (nl-llm-quantize--state-map-items state key)))
        (setq hash (nl-llm-quantize-djb2-hash
                    (nl-llm-quantize--gguf-pack-uint
                     (if (plist-member state key) 1 0) 1) hash))
        (when (plist-member state key)
          (setq hash (nl-llm-quantize-djb2-hash
                      (nl-llm-quantize--gguf-pack-uint (length items) 8) hash))
          (dolist (entry items)
            (let ((name (encode-coding-string (car entry) 'utf-8-unix))
                  (values (cdr entry)))
              (setq hash (nl-llm-quantize-djb2-hash
                          (nl-llm-quantize--gguf-pack-uint (length name) 8) hash)
                    hash (nl-llm-quantize-djb2-hash name hash)
                    hash (nl-llm-quantize-djb2-hash
                          (nl-llm-quantize--gguf-pack-uint (/ (length values) 4) 8)
                          hash)
                    hash (nl-llm-quantize-djb2-hash values hash)))))))
    (setq hash
          (nl-llm-quantize-djb2-hash
           (nl-llm-quantize--gguf-pack-uint
            (if (plist-member state :stats-schema) 1 0) 1) hash))
    (when (plist-member state :stats-schema)
      (let ((schema (plist-get state :stats-schema)))
        (unless (and (listp schema) (cl-every #'stringp schema))
          (error "Invalid quantization statistics schema"))
        (setq hash (nl-llm-quantize-djb2-hash
                    (nl-llm-quantize--gguf-pack-uint (length schema) 8) hash))
        (dolist (item schema)
          (let ((name (encode-coding-string item 'utf-8-unix)))
            (setq hash (nl-llm-quantize-djb2-hash
                        (nl-llm-quantize--gguf-pack-uint (length name) 8) hash)
                  hash (nl-llm-quantize-djb2-hash name hash))))))
    (let ((mapped (plist-get state :mapped)))
      (unless (and (listp mapped)
                   (cl-every (lambda (entry)
                               (and (consp entry) (integerp (car entry))
                                    (<= (- (ash 1 31)) (car entry))
                                    (< (car entry) (ash 1 31))
                                    (stringp (cdr entry)))) mapped))
        (error "Invalid quantization layer mapping"))
      (dolist (entry (sort (copy-sequence mapped)
                           (lambda (a b) (< (car a) (car b)))))
        (let ((block (car entry))
              (name (encode-coding-string (cdr entry) 'utf-8-unix)))
          (setq hash (nl-llm-quantize-djb2-hash
                      (nl-llm-quantize--gguf-pack-uint
                       (if (< block 0) (+ block (ash 1 32)) block) 4) hash)
                hash (nl-llm-quantize-djb2-hash
                      (nl-llm-quantize--gguf-pack-uint (length name) 8) hash)
                hash (nl-llm-quantize-djb2-hash name hash)))))
    (let ((probes (plist-get state :probe-rows)))
      (unless (and (listp probes)
                   (cl-every (lambda (probe)
                               (and (stringp (plist-get probe :name))
                                    (stringp (plist-get probe :type-name))
                                    (integerp (plist-get probe :type-id))
                                    (numberp (plist-get probe :dkl)))) probes))
        (error "Invalid quantization probe rows"))
      (dolist (probe (sort (copy-sequence probes)
                           (lambda (a b)
                             (let ((an (plist-get a :name))
                                   (bn (plist-get b :name))
                                   (at (plist-get a :type-id))
                                   (bt (plist-get b :type-id)))
                               (if (string= an bn) (< at bt)
                                 (string< an bn))))))
        (let ((name (encode-coding-string (plist-get probe :name) 'utf-8-unix))
              (type (encode-coding-string
                     (plist-get probe :type-name) 'utf-8-unix))
              (dkl (plist-get probe :dkl)))
          (setq hash (nl-llm-quantize-djb2-hash
                      (nl-llm-quantize--gguf-pack-uint (length name) 8) hash)
                hash (nl-llm-quantize-djb2-hash name hash)
                hash (nl-llm-quantize-djb2-hash
                      (nl-llm-quantize--gguf-pack-uint (length type) 8) hash)
                hash (nl-llm-quantize-djb2-hash type hash)
                hash (nl-llm-quantize-djb2-hash
                      (nl-llm-quantize--gguf-pack-value 12 dkl) hash))))
    hash)))

(defconst nl-llm-quantize--state-type-names
  '(iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs iq4_nl
    q2_k q3_k q4_0 q4_1 q4_k q5_0 q5_1 q5_k q6_k q8_0 f16 bf16)
  "GGML types accepted in the b13726 target-state candidate pool.")

(defun nl-llm-quantize--state-f64 (bits)
  "Decode binary64 BITS including subnormal, infinity, and NaN values."
  (let* ((sign (if (/= (logand bits #x8000000000000000) 0) -1.0 1.0))
         (exponent (logand (ash bits -52) #x7ff))
         (fraction (logand bits #xfffffffffffff)))
    (cond ((= exponent #x7ff)
           (if (= fraction 0) (* sign 1.0e+INF) 0.0e+NaN))
          ((= exponent 0)
           (* sign (float fraction) (expt 2.0 -1074)))
          (t (* sign (float (+ (ash 1 52) fraction))
                (expt 2.0 (- exponent 1023 52)))))))

(defun nl-llm-quantize--state-f32 (raw offset)
  "Decode a binary32 from RAW at OFFSET."
  (when (> (+ offset 4) (length raw))
    (error "Truncated quantization state file"))
  (aref (nl-llm-ggml-decode 'f32 (substring raw offset (+ offset 4)) 1) 0))

(defun nl-llm-quantize-encode-state (state)
  "Encode target STATE using b13726's `BPW-V2' or `DKL-V1' layout.
STATE is a plist with :model-id, optional :probed, and ordered :records. Each
record has :name, :choice, :min-bpw, :max-bpw, :n-elements, and :candidates;
candidate entries have :type, :bpw, :bytes, and :error. Return raw bytes."
  (let* ((model-id (plist-get state :model-id))
         (probed (plist-get state :probed))
         (records (plist-get state :records))
         (magic (if probed #x444b4c2d5631 #x4250572d5632))
         (bytes (concat (nl-llm-quantize--gguf-pack-uint magic 8)
                        (nl-llm-quantize--gguf-pack-uint model-id 8)
                        (nl-llm-quantize--gguf-pack-uint (length records) 8))))
    (unless (and (integerp model-id) (>= model-id 0)
                 (< model-id (ash 1 64)) (listp records)
                 (memq probed '(nil t)))
      (error "Invalid quantization state header"))
    (dolist (record records)
      (let* ((name (plist-get record :name))
             (name-bytes (and (stringp name)
                              (encode-coding-string name 'utf-8-unix)))
             (candidates (plist-get record :candidates))
             (choice (plist-get record :choice))
             (min-bpw (plist-get record :min-bpw))
             (max-bpw (plist-get record :max-bpw))
             (n-elements (plist-get record :n-elements)))
        (unless (and name-bytes (> (length name-bytes) 0)
                     (< (length name-bytes) 64)
                     (listp candidates) (> (length candidates) 0)
                     (<= (length candidates) (length nl-llm-quantize--state-type-names))
                     (integerp choice) (>= choice -1) (< choice (length candidates))
                     (numberp min-bpw) (numberp max-bpw)
                     (integerp n-elements) (>= n-elements 0))
          (error "Invalid quantization state record %S" record))
        (setq bytes
              (concat bytes
                      (nl-llm-quantize--gguf-pack-uint (length name-bytes) 4)
                      name-bytes
                      (nl-llm-quantize--gguf-pack-uint (length candidates) 8)
                      (nl-llm-quantize--gguf-pack-uint
                       (if (< choice 0) (+ choice (ash 1 32)) choice) 4)
                      (nl-llm-quantize--gguf-pack-value 6 min-bpw)
                      (nl-llm-quantize--gguf-pack-value 6 max-bpw)
                      (nl-llm-quantize--gguf-pack-uint n-elements 8)))
        (dolist (candidate candidates)
          (let* ((type (plist-get candidate :type))
                 (type-id (if (integerp type) type
                            (car (rassq type nl-llm-ggml--enum-names)))))
            (unless (and (integerp type-id)
                         (memq (cdr (assq type-id nl-llm-ggml--enum-names))
                               nl-llm-quantize--state-type-names)
                         (numberp (plist-get candidate :bpw))
                         (integerp (plist-get candidate :bytes))
                         (>= (plist-get candidate :bytes) 0)
                         (numberp (plist-get candidate :error)))
              (error "Invalid quantization state candidate %S" candidate))
            (setq bytes
                  (concat bytes
                          (nl-llm-quantize--gguf-pack-uint type-id 4)
                          (nl-llm-quantize--gguf-pack-value
                           6 (plist-get candidate :bpw))
                          (nl-llm-quantize--gguf-pack-uint
                           (plist-get candidate :bytes) 8)
                          (nl-llm-quantize--gguf-pack-value
                           12 (plist-get candidate :error))))))))
    bytes))

(defun nl-llm-quantize-decode-state (raw &optional expected-model-id probed)
  "Decode b13726 target checkpoint bytes RAW.
When EXPECTED-MODEL-ID or PROBED is non-nil, reject an identity or scoring
mode mismatch. Return the header and ordered tensor candidate records."
  (unless (and (stringp raw) (not (multibyte-string-p raw)))
    (error "Quantization state must be raw bytes"))
  (let* ((size (length raw)) (offset 0)
         (magic (nl-llm-quantize--gguf-u64 raw offset))
         (model-id (nl-llm-quantize--gguf-u64 raw (+ offset 8)))
         (count (nl-llm-quantize--gguf-u64 raw (+ offset 16)))
         (expected-magic (if probed #x444b4c2d5631 #x4250572d5632))
         (records nil))
    (setq offset 24)
    (unless (and (or (= magic #x4250572d5632) (= magic #x444b4c2d5631))
                 (or (null expected-model-id) (= model-id expected-model-id))
                 (or (null probed) (= magic expected-magic))
                 (<= count (/ (max 0 (- size offset)) 24)))
      (error "Invalid or mismatched quantization state header"))
    (dotimes (_ count)
      (let* ((name-size (nl-llm-quantize--gguf-directory-u32 raw offset))
             (name-start (+ offset 4))
             (name-end (+ name-start name-size)))
        (unless (and (> name-size 0) (< name-size 64) (<= name-end size))
          (error "Invalid or truncated quantization state tensor name"))
        (let* ((name (decode-coding-string (substring raw name-start name-end)
                                           'utf-8-unix))
               (candidates-count (nl-llm-quantize--gguf-u64 raw name-end))
               (choice-offset (+ name-end 8))
               (choice-bits (nl-llm-quantize--gguf-directory-u32 raw choice-offset))
               (choice (if (>= choice-bits #x80000000)
                           (- choice-bits #x100000000) choice-bits))
               (min-bpw (nl-llm-quantize--state-f32 raw (+ choice-offset 4)))
               (max-bpw (nl-llm-quantize--state-f32 raw (+ choice-offset 8)))
               (n-elements (nl-llm-quantize--gguf-u64 raw (+ choice-offset 12)))
               (candidate-offset (+ choice-offset 20))
               (candidates nil))
          (unless (and (> candidates-count 0)
                       (<= candidates-count
                           (length nl-llm-quantize--state-type-names))
                       (<= (+ candidate-offset (* candidates-count 24)) size))
            (error "Invalid or truncated quantization state candidates"))
          (dotimes (_ candidates-count)
            (let* ((type-id (nl-llm-quantize--gguf-directory-u32 raw candidate-offset))
                   (type (cdr (assq type-id nl-llm-ggml--enum-names)))
                   (bpw (nl-llm-quantize--state-f32 raw (+ candidate-offset 4)))
                   (tensor-bytes (nl-llm-quantize--gguf-u64 raw (+ candidate-offset 8)))
                   (error-bits (nl-llm-quantize--gguf-u64 raw (+ candidate-offset 16)))
                   (error-value (nl-llm-quantize--state-f64 error-bits)))
              (unless (memq type nl-llm-quantize--state-type-names)
                (error "Invalid quantization state type id %d" type-id))
              (push (list :type type :bpw bpw :bytes tensor-bytes
                          :error error-value)
                    candidates)
              (setq candidate-offset (+ candidate-offset 24))))
          (unless (and (>= choice -1) (< choice candidates-count))
            (error "Invalid quantization state choice"))
          (push (list :name name :choice choice :min-bpw min-bpw
                      :max-bpw max-bpw :n-elements n-elements
                      :candidates (nreverse candidates)) records)
          (setq offset candidate-offset))))
    (list :magic magic :model-id model-id :probed (= magic #x444b4c2d5631)
          :records (nreverse records) :bytes-read offset)))

(defun nl-llm-quantize-save-state-file (state path)
  "Save target checkpoint STATE atomically to PATH using b13726's layout.
The encoded bytes are first written to PATH with `.tmp' appended, then
renamed over the destination.  Signal an error if the write or replacement
fails; return PATH after a successful installation."
  (unless (and (stringp path) (not (string= path "")))
    (error "State path must be a nonempty string"))
  (let* ((temporary (concat path ".tmp"))
         (bytes (nl-llm-quantize-encode-state state))
         (coding-system-for-write 'binary))
    (unwind-protect
        (progn
          (with-temp-buffer
            (set-buffer-multibyte nil)
            (insert bytes)
            (write-region (point-min) (point-max) temporary nil 'silent))
          (rename-file temporary path t)
          path)
      (when (file-exists-p temporary)
        (delete-file temporary)))))

(defun nl-llm-quantize-load-state-file (path expected-model-id probed)
  "Load b13726 target checkpoint PATH for EXPECTED-MODEL-ID and PROBED mode.
Return a plist with :status `loaded' and :state when compatible, otherwise
`:status `ignored' and :reason describing the rescore decision."
  (unless (and (stringp path) (not (string= path ""))
               (integerp expected-model-id) (>= expected-model-id 0)
               (< expected-model-id (ash 1 64)) (memq probed '(nil t)))
    (error "Invalid state-file load arguments"))
  (if (not (file-exists-p path))
      (list :status 'ignored :reason 'missing)
    (condition-case nil
        (let ((raw (with-temp-buffer
                     (set-buffer-multibyte nil)
                     (insert-file-contents-literally path)
                     (buffer-string))))
          (if (< (length raw) 16)
              (list :status 'ignored :reason 'truncated-header)
            (let* ((magic (nl-llm-quantize--gguf-u64 raw 0))
                   (model-id (nl-llm-quantize--gguf-u64 raw 8))
                   (expected-magic (if probed #x444b4c2d5631 #x4250572d5632))
                   (other-magic (if probed #x4250572d5632 #x444b4c2d5631)))
              (cond
               ((= magic other-magic)
                (list :status 'ignored :reason 'scoring-mode))
               ((/= model-id expected-model-id)
                (list :status 'ignored :reason 'model-id))
               ((/= magic expected-magic)
                (list :status 'ignored :reason 'invalid-magic))
               (t
                (condition-case nil
                    (list :status 'loaded
                          :state (nl-llm-quantize-decode-state raw
                                                               expected-model-id probed))
                  (error (list :status 'ignored :reason 'invalid-or-truncated))))))))
      (file-error (list :status 'ignored :reason 'unreadable)))))

(defun nl-llm-quantize-load-gguf-target-state
    (directory imatrix options mapped &optional original-directory)
  "Resolve and load an enabled target checkpoint for GGUF DIRECTORY.
IMATRIX, OPTIONS, and MAPPED are the inputs used to compute the composite
model identity.  SOURCE-DIRECTORY defaults to DIRECTORY and may preserve the
unpruned model metadata when DIRECTORY contains remapped tensors.  Return nil
when :state-file was not requested, otherwise return the resolved path,
identity, and load result (including an ignored reason when rescoring is
needed).  ORIGINAL-DIRECTORY may preserve unpruned metadata."
  (when (plist-member options :state-file)
    (let* ((model-directory (or original-directory directory))
           (matrix (if (stringp imatrix)
                       (nl-llm-quantize-read-imatrix-file imatrix) imatrix))
           (model-id (nl-llm-quantize-gguf-state-model-id
                      model-directory imatrix options mapped))
           (metadata (plist-get model-directory :metadata))
           (name (nl-llm-quantize--gguf-get metadata "general.name"))
           (architecture (nl-llm-quantize--gguf-get
                          metadata "general.architecture"))
           (prepared (nl-llm-quantize-prepare-probes
                      (if (and (listp matrix) (plist-member matrix :entries))
                          matrix nil)
                      options))
           (probed (and (plist-get prepared :probes) t))
           (path (nl-llm-quantize-state-file-name
                  model-id name architecture (plist-get options :state-file))))
      (nl-llm-quantize-validate-state-file path)
      (append (nl-llm-quantize-load-state-file path model-id probed)
              (list :path path :model-id model-id :probed probed)))))

(defun nl-llm-quantize-validate-state-file (path)
  "Validate PATH like b13726's target checkpoint preflight.
An absent explicit path is created exclusively and removed again; existing
files must be readable. Empty PATH selects b13726's model-derived default and
is left to the caller, which must compute the model identity first."
  (unless (and (stringp path) (not (string= path "")))
    (error "Explicit state path must be a nonempty string"))
  (if (file-exists-p path)
      (unless (condition-case nil
                  (progn
                    (with-temp-buffer
                      (set-buffer-multibyte nil)
                      (insert-file-contents-literally path nil 0 1))
                    t)
                (file-error nil))
        (error "Cannot read state file %s" path))
    (let ((coding-system-for-write 'binary))
      (write-region "" nil path nil 'silent nil 'excl))
    (delete-file path))
  path)

(defun nl-llm-quantize--split-path (prefix split-no split-count)
  "Return a path using b13726's `llama_split_path' rule.
PREFIX is a shard filename prefix; SPLIT-NO is zero-based."
  (unless (and (stringp prefix) (integerp split-no) (>= split-no 0)
               (integerp split-count) (> split-count split-no)
               (<= split-count 65535))
    (error "Invalid GGUF split path arguments"))
  (format "%s-%05d-of-%05d.gguf" prefix (1+ split-no) split-count))

(defun nl-llm-quantize--split-output-path (output)
  "Return b13726's one-shard output path for OUTPUT.
`llama-quantize' strips a trailing five-character `.gguf' suffix when
`--keep-split' is active, then `llama_split_path' appends the shard numbers."
  (unless (stringp output)
    (error "Split output path must be a string"))
  (nl-llm-quantize--split-path
   (if (string-match-p (regexp-quote ".gguf") output)
       (substring output 0 (max 0 (- (length output) 5)))
     output)
   0 1))

(defconst nl-llm-quantize--b13726-reference-build
  '(:version "1.2.0-dev" :build-number 1 :commit "5ddea81"
    :compiler "GNU 14.2.0" :target "Linux x86_64")
  "Build fields from the pinned b13726 reference build used by this task.")

(defun nl-llm-quantize-build-info (&optional fields)
  "Format b13726 build FIELDS like `llama_print_build_info'.
When FIELDS is nil, use the pinned reference-build fields in this file."
  (let ((fields (or fields nl-llm-quantize--b13726-reference-build)))
    (unless (and (stringp (plist-get fields :version))
                 (integerp (plist-get fields :build-number))
                 (stringp (plist-get fields :commit))
                 (stringp (plist-get fields :compiler))
                 (stringp (plist-get fields :target)))
      (error "Invalid quantize build information"))
    (format "version: %s (build %d, commit %s)\nbuilt with %s for %s\n"
            (plist-get fields :version) (plist-get fields :build-number)
            (plist-get fields :commit) (plist-get fields :compiler)
            (plist-get fields :target))))

(defun nl-llm-quantize-dispatch-command (arguments)
  "Parse and execute a supported GGUF request from command-line ARGUMENTS.
The adapter runs `nl-llm-quantize-gguf-file' in-process for ordinary GGUF
conversion.  `--dry-run' returns the resolved request without writing output;
it does not reproduce the executable's model-load report or checkpoint file.
The result includes the pinned b13726 build-info text and measured elapsed
milliseconds in both timing slots."
  (let* ((request (nl-llm-quantize-parse-command-line arguments))
         (options (copy-sequence (plist-get request :options)))
         (ftype (plist-get request :ftype))
         (kv (plist-get options :kv-overrides)))
    (when (equal (plist-get ftype :name) "COPY")
      (setq options (plist-put options :only-copy t)))
    (when kv
      (setq options
            (plist-put
             options :metadata-overrides
             (append
              (plist-get options :metadata-overrides)
              (mapcar
               (lambda (entry)
                 (cons (plist-get entry :key)
                       (list :type (pcase (plist-get entry :type)
                                     ('int 4) ('float 6) ('bool 7) ('str 8))
                             :value (if (eq (plist-get entry :type) 'int)
                                        (abs (plist-get entry :value))
                                      (plist-get entry :value)))))
               kv)))))
    (let* ((started (float-time))
           (result
            (nl-llm-quantize-gguf-file
             (plist-get request :input)
             (unless (plist-get options :dry-run) (plist-get request :output))
             (plist-get ftype :name) (plist-get request :overrides) options
             (plist-get request :imatrix)))
           (elapsed-ms (* 1000.0 (- (float-time) started))))
      (setq result (plist-put result :command-request request))
      (setq result (plist-put result :build-info (nl-llm-quantize-build-info)))
      (setq result (plist-put result :quantize-time-ms elapsed-ms))
      (setq result (plist-put result :total-time-ms elapsed-ms))
      (plist-put result :timing-report
                 (format "\nmain: quantize time = %8.2f ms\nmain:    total time = %8.2f ms\n"
                         elapsed-ms elapsed-ms)))))

(provide 'nl-llm-quantize-options)

;;; quantize.el ends here
