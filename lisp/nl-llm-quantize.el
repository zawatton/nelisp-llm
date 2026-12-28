;;; nl-llm-quantize.el --- GGML scalar decoding -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Code:

(require 'cl-lib)
(require 'nl-llm-ggml-types)

(defun nl-llm-ggml--read-u16le (string offset)
  "Read an unsigned little-endian word from STRING at OFFSET."
  (+ (aref string offset) (ash (aref string (1+ offset)) 8)))

(defun nl-llm-ggml--read-u32le (string offset)
  "Read an unsigned little-endian dword from STRING at OFFSET."
  (let ((value 0) (i 0))
    (while (< i 4)
      (setq value (+ value (ash (aref string (+ offset i)) (* 8 i)))
            i (1+ i)))
    value))

(defun nl-llm-ggml--ieee-to-float (bits exponent-bits fraction-bits bias)
  "Convert IEEE BITS with the supplied field widths to an Elisp float."
  (let* ((fraction-mask (1- (ash 1 fraction-bits)))
         (exponent-mask (1- (ash 1 exponent-bits)))
         (fraction (logand bits fraction-mask))
         (exponent (logand (ash bits (- fraction-bits)) exponent-mask))
         (negative (/= 0 (logand bits (ash 1 (+ exponent-bits fraction-bits)))))
         (value (cond
                 ((= exponent 0)
                  (* fraction (expt 2.0 (- 1 bias fraction-bits))))
                 ((= exponent exponent-mask)
                  (if (= fraction 0)
                      (string-to-number (if negative "-1.0e+INF" "1.0e+INF"))
                    ;; Emacs and NeLisp both accept IEEE infinity.  NaN payloads
                    ;; are not representable in Lisp numeric equality.
                    (string-to-number "0.0e+NaN")))
                 (t (* (+ (ash 1 fraction-bits) fraction)
                       (expt 2.0 (- exponent bias fraction-bits)))))))
    (if negative (- value) value)))

(defun nl-llm-ggml--type-name (type)
  "Return normalized GGML TYPE name."
  (plist-get (nl-llm-ggml-type type) :name))

(defun nl-llm-ggml--float-to-f32-bits (value)
  "Return VALUE rounded to IEEE binary32, as an unsigned bit pattern."
  (let ((negative (< value 0.0)))
    (if (= value 0.0)
        (if (string-prefix-p "-" (format "%s" value)) #x80000000 0)
      (let* ((magnitude (abs value))
             (exponent (floor (log magnitude 2.0)))
             (bits (if (< exponent -126)
                       (min (round (* magnitude (expt 2.0 149))) #x7fffff)
                     (let ((fraction
                            (round (* (- (/ magnitude (expt 2.0 exponent)) 1.0)
                                      8388608.0))))
                       (when (>= fraction 8388608)
                         (setq fraction 0 exponent (1+ exponent)))
                       (if (> exponent 127) #x7f800000
                         (logior (ash (+ exponent 127) 23) fraction))))))
        (if negative (logior bits #x80000000) bits)))))

(defun nl-llm-ggml--write-u32le (string offset value)
  "Write unsigned VALUE into STRING at OFFSET as little-endian bytes."
  (dotimes (i 4)
    (aset string (+ offset i) (logand 255 (ash value (- (* i 8)))))))

(defun nl-llm-ggml--vector-to-f32-string (values)
  "Encode VALUES as little-endian IEEE binary32 bytes."
  (let ((result (make-string (* 4 (length values)) 0)))
    (dotimes (i (length values))
      (nl-llm-ggml--write-u32le result (* i 4)
                               (nl-llm-ggml--float-to-f32-bits (aref values i))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml-decode (type string n)
  "Decode N scalar values of TYPE from little-endian STRING.
Implemented scalar types are f32, f16, and bf16."
  (let* ((name (nl-llm-ggml--type-name type))
         (descriptor (nl-llm-ggml-type type))
         (block (plist-get descriptor :block))
         (block-bytes (plist-get descriptor :bytes))
         (width (cond ((member name '("f32")) 4)
                      ((member name '("f16" "bf16")) 2)
                      ((member name '("q1_0" "q2_0" "q4_0" "q4_1"
                                      "q5_0" "q5_1" "q8_0")) nil)
                      (t (error "Decoder not implemented for GGML type %s" name))))
         (required (if width (* n width)
                     (* (/ n block) block-bytes))))
    (unless (and (integerp n) (>= n 0) (= (% n block) 0)
                 (= (length string) required))
      (error "Expected %d bytes for %d values of %s, got %d"
             required n name (length string)))
    (let ((result (make-vector n 0.0)) (offset 0) (i 0))
      (when (null width)
        (let ((base 0))
          (while (< base n)
            (let* ((d (nl-llm-ggml--ieee-to-float
                       (nl-llm-ggml--read-u16le string offset) 5 10 15))
                   (m (if (member name '("q4_1" "q5_1"))
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--read-u16le string (+ offset 2)) 5 10 15)
                        0.0))
                   (qoff (+ offset (cond ((string= name "q4_0") 2)
                                         ((string= name "q4_1") 4)
                                         ((string= name "q5_0") 6)
                                         ((string= name "q5_1") 8)
                                         (t 2)))))
              (cond
               ((member name '("q1_0" "q2_0"))
                (dotimes (j block)
                  (let* ((bits-per (if (string= name "q1_0") 1 2))
                         (bit-offset (* (% j (/ 8 bits-per)) bits-per))
                         (q (logand (ash (aref string
                                               (+ qoff (/ j (/ 8 bits-per))))
                                         (- bit-offset))
                                    (1- (ash 1 bits-per)))))
                    (aset result (+ base j)
                          (* (if (string= name "q1_0")
                                 (if (= q 0) -1 1) (1- q)) d)))))
               ((member name '("q4_0" "q4_1"))
                (dotimes (j 16)
                  (let ((byte (aref string (+ qoff j))))
                    (let ((lo (if (string= name "q4_0")
                                  (- (logand byte 15) 8) (logand byte 15)))
                          (hi (if (string= name "q4_0")
                                  (- (ash byte -4) 8) (ash byte -4))))
                      (aset result (+ base j)
                            (if (string= name "q4_0") (* lo d) (+ (* lo d) m)))
                      (aset result (+ base j 16)
                            (if (string= name "q4_0") (* hi d) (+ (* hi d) m)))))))
               ((member name '("q5_0" "q5_1"))
                (let ((qh (nl-llm-ggml--read-u32le
                           string (+ offset (if (string= name "q5_0") 2 4))))
                      (center (if (string= name "q5_0") 16 0)))
                  (dotimes (j 16)
                    (let* ((byte (aref string (+ qoff j)))
                           (lo (+ (logand byte 15)
                                  (if (/= 0 (logand (ash qh (- j)) 1)) 16 0)))
                           (hi (+ (ash byte -4)
                                  (if (/= 0 (logand (ash qh (- (+ j 16))) 1)) 16 0))))
                      (aset result (+ base j)
                            (if (= center 16) (* (- lo center) d)
                              (+ (* lo d) m)))
                      (aset result (+ base j 16)
                            (if (= center 16) (* (- hi center) d)
                              (+ (* hi d) m)))))))
               (t
                (dotimes (j 32)
                  (let ((q (aref string (+ qoff j))))
                    (aset result (+ base j)
                          (* (if (>= q 128) (- q 256) q) d))))))
              (setq base (+ base block) offset (+ offset block-bytes)))))
        (setq i n))
      (while (< i n)
        (aset result i
              (cond ((string= name "f32")
                     (nl-llm-ggml--ieee-to-float
                      (nl-llm-ggml--read-u32le string offset) 8 23 127))
                    ((string= name "f16")
                     (nl-llm-ggml--ieee-to-float
                      (nl-llm-ggml--read-u16le string offset) 5 10 15))
                    (t (nl-llm-ggml--ieee-to-float
                        (ash (nl-llm-ggml--read-u16le string offset) 16)
                        8 23 127))))
        (setq offset (+ offset width) i (1+ i)))
      result)))

(defun nl-llm-ggml-decode-to-f32-string (type string n)
  "Return N decoded TYPE values as a little-endian f32 unibyte STRING."
  (let ((name (nl-llm-ggml--type-name type)))
    (cond
     ((string= name "f32")
      (unless (= (length string) (* n 4))
        (error "Invalid f32 byte count"))
      (encode-coding-string (copy-sequence string) 'binary))
     ((member name '("f16" "bf16"))
      (unless (= (length string) (* n 2))
        (error "Invalid 16-bit float byte count"))
      (let ((result (make-string (* n 4) 0)))
        (let ((i 0))
          (while (< i n)
          (let* ((word (nl-llm-ggml--read-u16le string (* i 2)))
                 (bits (if (string= name "f16")
                           (nl-llm-ggml--half-to-f32-bits word)
                         (ash word 16))))
            (dotimes (j 4)
              (aset result (+ (* i 4) j) (logand 255 (ash bits (- (* j 8)))))))
            (setq i (1+ i))))
        (encode-coding-string result 'binary)))
     ((member name '("q1_0" "q2_0" "q4_0" "q4_1"
                     "q5_0" "q5_1" "q8_0"))
      (nl-llm-ggml--vector-to-f32-string
       (nl-llm-ggml-decode type string n)))
     (t (error "Decoder not implemented for GGML type %s" name)))))

(defun nl-llm-ggml--half-to-f32-bits (bits)
  "Expand IEEE binary16 BITS to the exact IEEE binary32 representation."
  (let* ((sign (logand bits #x8000))
         (exponent (logand (ash bits -10) 31))
         (fraction (logand bits 1023)))
    (cond ((= exponent 0)
           (if (= fraction 0) (ash sign 16)
             (let ((shift 0))
               (while (= 0 (logand fraction #x400))
                 (setq fraction (ash fraction 1) shift (1+ shift)))
               (setq fraction (logand fraction #x3ff))
               (logior (ash sign 16) (ash (+ 113 (- shift)) 23)
                       (ash fraction 13)))))
          ((= exponent 31)
           (logior (ash sign 16) #x7f800000 (ash fraction 13)))
          (t (logior (ash sign 16) (ash (+ exponent 112) 23)
                     (ash fraction 13))))))

(provide 'nl-llm-quantize)

;;; nl-llm-quantize.el ends here
