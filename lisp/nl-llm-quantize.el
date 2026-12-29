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

(defun nl-llm-ggml--read-uintle (string offset width)
  "Read WIDTH bytes as an unsigned little-endian integer from STRING."
  (let ((value 0) (i 0))
    (while (< i width)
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
                      (if negative -1.0e+INF 1.0e+INF)
                    ;; Lisp preserves the NaN value, though not its payload.
                    0.0e+NaN))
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

(defconst nl-llm-ggml--fp4-values
  [0 1 2 3 4 6 8 12 0 -1 -2 -3 -4 -6 -8 -12]
  "Doubled E2M1 values used by MXFP4 and NVFP4 blocks.")

(defconst nl-llm-ggml--iq4-nl-values
  [-127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113]
  "The nonlinear IQ4_NL lookup table from llama.cpp b13726.")

(defun nl-llm-ggml--e8m0-half (value)
  "Decode MXFP4 E8M0 VALUE to its scale as a Lisp float."
  (expt 2.0 (- value 128)))

(defun nl-llm-ggml--ue4m3 (value)
  "Decode the b13726 unsigned E4M3 scale VALUE."
  (if (or (= value 0) (= value 127)) 0.0
    (let ((exponent (logand (ash value -3) 15))
          (mantissa (logand value 7)))
      (* 0.5 (if (= exponent 0)
                 (* mantissa (expt 2.0 -9))
               (* (+ 1.0 (/ mantissa 8.0)) (expt 2.0 (- exponent 7))))))))

(defun nl-llm-ggml--f8-e4m3-bits (value)
  "Expand one b13726 F8_E4M3 byte VALUE to binary32 bits."
  (let ((magnitude (logand value 127)))
    (if (= magnitude 127) #x7fc00000
      (let ((exponent (logand (ash magnitude -3) 15))
            (mantissa (logand magnitude 7)))
        (logior (if (= exponent 0)
                    (nl-llm-ggml--float-to-f32-bits
                     (* mantissa (expt 2.0 -9)))
                  (logior (ash (+ exponent 120) 23) (ash mantissa 20)))
                (if (/= 0 (logand value 128)) #x80000000 0))))))

(defun nl-llm-ggml--get-scale-min-k4 (string offset group)
  "Return the scale and minimum bytes for K4 GROUP in STRING at OFFSET."
  (if (< group 4)
      (vector (logand (aref string (+ offset group)) 63)
              (logand (aref string (+ offset group 4)) 63))
    (let ((q offset))
      (vector (logior (logand (aref string (+ q group 4)) 15)
                      (ash (ash (aref string (+ q group -4)) -6) 4))
              (logior (ash (aref string (+ q group 4)) -4)
                      (ash (ash (aref string (+ q group)) -6) 4))))))

(defun nl-llm-ggml-decode (type string n)
  "Decode N scalar values of TYPE from little-endian STRING.
Decodes implemented scalar and block GGML types to a float vector."
  (let* ((name (nl-llm-ggml--type-name type))
         (descriptor (nl-llm-ggml-type type))
         (block (plist-get descriptor :block))
         (block-bytes (plist-get descriptor :bytes))
         (width (cond ((member name '("f32" "i32")) 4)
                      ((member name '("f16" "bf16" "i16")) 2)
                      ((member name '("i64" "f64")) 8)
                      ((string= name "i8") 1)
                      ((string= name "f8_e4m3") 1)
                      ((member name '("q1_0" "q2_0" "q4_0" "q4_1"
                                      "q5_0" "q5_1" "q8_0" "q8_1" "mxfp4" "nvfp4"
                                      "tq1_0" "tq2_0" "ptq1_0" "iq4_nl" "iq4_xs" "q8_K" "q2_K" "q3_K"
                                      "q6_K" "q4_K" "q5_K")) nil)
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
            (let* ((d (cond ((string= name "mxfp4")
                            (nl-llm-ggml--e8m0-half (aref string offset)))
                           ((string= name "q8_K")
                            (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--read-u32le string offset) 8 23 127))
                           ((member name '("tq1_0" "tq2_0" "ptq1_0"))
                            (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--read-u16le string
                                                     (+ offset block-bytes -2))
                             5 10 15))
                           ((string= name "q2_K")
                            (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--read-u16le string (+ offset 80)) 5 10 15))
                           ((string= name "q3_K")
                            (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--read-u16le string (+ offset 108)) 5 10 15))
                           ((string= name "q6_K")
                            (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--read-u16le string (+ offset 208)) 5 10 15))
                           ((string= name "nvfp4") 0.0)
                           (t (nl-llm-ggml--ieee-to-float
                               (nl-llm-ggml--read-u16le string offset) 5 10 15))))
                   (m (if (member name '("q4_1" "q5_1" "q4_K" "q5_K"))
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--read-u16le string (+ offset 2)) 5 10 15)
                        0.0))
                   (qoff (+ offset (cond ((string= name "q4_0") 2)
                                         ((string= name "q4_1") 4)
                                         ((string= name "q5_0") 6)
                                         ((string= name "q5_1") 8)
                                         ((string= name "q8_1") 4)
                                         ((string= name "mxfp4") 1)
                                         ((string= name "q8_K") 4)
                                         ((string= name "nvfp4") 4)
                                         ((member name '("tq1_0" "tq2_0" "ptq1_0")) 0)
                                         ((string= name "iq4_nl") 2)
                                         ((string= name "iq4_xs") 8)
                                         ((string= name "q2_K") 16)
                                         ((string= name "q6_K") 0)
                                         ((string= name "q4_K") 16)
                                         ((string= name "q5_K") 48)
                                         (t 2)))))
              (cond
               ((member name '("tq1_0" "ptq1_0"))
                (let* ((qs-count (if (string= name "tq1_0") 48 24))
                       (qh-offset (+ offset qs-count))
                       (qh-count (if (string= name "tq1_0") 4 2))
                       (chunks (if (string= name "tq1_0") '(32 16) '(16 8)))
                       (powers [1 3 9 27 81])
                       (dst 0) (start 0))
                  (dolist (chunk chunks)
                    (dotimes (plane 5)
                      (dotimes (j chunk)
                        (let* ((q (logand (* (aref string (+ qoff start j))
                                             (aref powers plane)) 255))
                               (trit (1- (ash (* q 3) -8))))
                          (aset result (+ base dst) (* trit d))
                          (setq dst (1+ dst)))))
                    (setq start (+ start chunk)))
                  (dotimes (plane 4)
                    (dotimes (j qh-count)
                      (let* ((q (logand (* (aref string (+ qh-offset j))
                                           (aref powers plane)) 255))
                             (trit (1- (ash (* q 3) -8))))
                        (aset result (+ base dst) (* trit d))
                        (setq dst (1+ dst)))))))
               ((string= name "tq2_0")
                (let ((dst 0))
                  (dotimes (chunk 2)
                    (dotimes (plane 4)
                      (dotimes (j 32)
                        (let* ((byte (aref string (+ qoff (* chunk 32) j)))
                               (q (logand (ash byte (- (* plane 2))) 3)))
                          (aset result (+ base dst) (* (1- q) d))
                          (setq dst (1+ dst))))))))
               ((string= name "q2_K")
                (let ((dmin (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--read-u16le string (+ offset 82)) 5 10 15)))
                  (dotimes (chunk 2)
                    (dotimes (plane 4)
                      (dotimes (side 2)
                        (let* ((scale-byte
                                (aref string (+ offset (* chunk 8) (* plane 2) side)))
                               (scale (* d (logand scale-byte 15)))
                               (minimum (* dmin (ash scale-byte -4)))
                               (qbase (+ qoff (* chunk 32) (* side 16)))
                               (dst-base (+ base (* chunk 128) (* plane 32) (* side 16))))
                          (dotimes (j 16)
                            (let* ((byte (aref string (+ qbase j)))
                                   (q (logand (ash byte (- (* plane 2))) 3)))
                              (aset result (+ dst-base j) (- (* scale q) minimum))))))))))
               ((string= name "q6_K")
                (dotimes (chunk 2)
                  (dotimes (j 32)
                    (let* ((ql (+ offset (* chunk 64)))
                           (qh (+ offset 128 (* chunk 32)))
                           (sc (+ offset 192 (* chunk 8)))
                           (l (aref string (+ ql j)))
                           (h (aref string (+ qh j)))
                           (q1 (- (logior (logand l 15) (ash (logand h 3) 4)) 32))
                           (q2 (- (logior (logand (aref string (+ ql j 32)) 15)
                                          (ash (logand (ash h -2) 3) 4)) 32))
                           (q3 (- (logior (ash l -4) (ash (logand (ash h -4) 3) 4)) 32))
                           (q4 (- (logior (ash (aref string (+ ql j 32)) -4)
                                          (ash (ash h -6) 4)) 32))
                           (is (+ sc (/ j 16))))
                      (aset result (+ base (* chunk 128) j)
                            (* d (if (>= (aref string is) 128)
                                     (- (aref string is) 256) (aref string is)) q1))
                      (aset result (+ base (* chunk 128) 32 j)
                            (* d (let ((s (aref string (+ is 2))))
                                   (if (>= s 128) (- s 256) s)) q2))
                      (aset result (+ base (* chunk 128) 64 j)
                            (* d (let ((s (aref string (+ is 4))))
                                   (if (>= s 128) (- s 256) s)) q3))
                      (aset result (+ base (* chunk 128) 96 j)
                            (* d (let ((s (aref string (+ is 6))))
                                   (if (>= s 128) (- s 256) s)) q4))))))
               ((string= name "q3_K")
                (dotimes (chunk 2)
                  (dotimes (plane 4)
                    (dotimes (side 2)
                      (let* ((group (+ (* chunk 8) (* plane 2) side))
                             (scales (+ offset 96))
                             (low-byte (aref string (+ scales (% group 8))))
                             (high-byte (aref string (+ scales 8 (% group 4))))
                             (low (if (< group 8) (logand low-byte 15)
                                    (ash low-byte -4)))
                             (high (logand (ash high-byte (- (* 2 (/ group 4)))) 3))
                             (scale (- (+ low (* high 16)) 32))
                             (mask (ash 1 (+ (* chunk 4) plane)))
                             (qbase (+ offset 32 (* chunk 32) (* side 16)))
                             (hbase (+ offset (* side 16)))
                             (dst (+ base (* chunk 128) (* plane 32) (* side 16))))
                        (dotimes (j 16)
                          (let* ((byte (aref string (+ qbase j)))
                                 (q (logand (ash byte (- (* plane 2))) 3))
                                 (high-bit (if (= 0 (logand
                                                     (aref string (+ hbase j)) mask))
                                               4 0)))
                            (aset result (+ dst j) (* d scale (- q high-bit))))))))))
               ((member name '("q4_K" "q5_K"))
                (dotimes (pair 4)
                  (let* ((group0 (* pair 2))
                         (scale-min0 (nl-llm-ggml--get-scale-min-k4 string (+ offset 4) group0))
                         (scale-min1 (nl-llm-ggml--get-scale-min-k4 string (+ offset 4) (1+ group0)))
                         (qbase (+ qoff (* pair 32)))
                         (qh-mask (ash 1 group0)))
                    (dotimes (j 32)
                      (let* ((byte (aref string (+ qbase j)))
                             (high (if (string= name "q5_K")
                                       (aref string (+ offset 16 j)) 0))
                             (q0 (+ (logand byte 15)
                                    (if (/= 0 (logand high qh-mask)) 16 0)))
                             (q1 (+ (ash byte -4)
                                    (if (/= 0 (logand high (ash qh-mask 1))) 16 0)))
                             (dst (+ base (* pair 64) j)))
                        (aset result dst
                              (- (* d (aref scale-min0 0) q0)
                                 (* m (aref scale-min0 1))))
                        (aset result (+ dst 32)
                              (- (* d (aref scale-min1 0) q1)
                                 (* m (aref scale-min1 1)))))))))
               ((string= name "iq4_nl")
                (dotimes (j 16)
                  (let ((byte (aref string (+ qoff j))))
                    (aset result (+ base j)
                          (* (aref nl-llm-ggml--iq4-nl-values (logand byte 15)) d))
                    (aset result (+ base j 16)
                          (* (aref nl-llm-ggml--iq4-nl-values (ash byte -4)) d)))))
               ((string= name "iq4_xs")
                (let ((scales-high (nl-llm-ggml--read-u16le string (+ offset 2))))
                  (dotimes (group 8)
                    (let* ((scales-low (aref string (+ offset 4 (/ group 2))))
                           (low (logand (ash scales-low (* -4 (% group 2))) 15))
                           (high (logand (ash scales-high (- (* 2 group))) 3))
                           (scale (- (+ low (* high 16)) 32))
                           (qbase (+ qoff (* group 16)))
                           (dst (+ base (* group 32))))
                      (dotimes (j 16)
                        (let ((byte (aref string (+ qbase j))))
                          (aset result (+ dst j)
                                (* d scale (aref nl-llm-ggml--iq4-nl-values
                                                (logand byte 15))))
                          (aset result (+ dst 16 j)
                                (* d scale (aref nl-llm-ggml--iq4-nl-values
                                                (ash byte -4))))))))))
               ((string= name "mxfp4")
                (dotimes (j 16)
                  (let ((byte (aref string (+ qoff j))))
                    (aset result (+ base j)
                          (* (aref nl-llm-ggml--fp4-values (logand byte 15)) d))
                    (aset result (+ base j 16)
                          (* (aref nl-llm-ggml--fp4-values (ash byte -4)) d)))))
               ((string= name "nvfp4")
                (dotimes (sub 4)
                  (let ((scale (nl-llm-ggml--ue4m3 (aref string (+ offset sub)))))
                    (dotimes (j 8)
                      (let ((byte (aref string (+ qoff (* sub 8) j))))
                        (aset result (+ base (* sub 16) j)
                              (* (aref nl-llm-ggml--fp4-values (logand byte 15)) scale))
                        (aset result (+ base (* sub 16) j 8)
                              (* (aref nl-llm-ggml--fp4-values (ash byte -4)) scale)))))))
               ((string= name "q8_K")
                (dotimes (j 256)
                  (let ((q (aref string (+ qoff j))))
                    (aset result (+ base j)
                          (* (if (>= q 128) (- q 256) q) d)))))
               ((string= name "q8_1")
                (dotimes (j 32)
                  (let ((q (aref string (+ qoff j))))
                    (aset result (+ base j)
                          (* (if (>= q 128) (- q 256) q) d)))))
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
                    ((string= name "f64")
                     (nl-llm-ggml--ieee-to-float
                      (nl-llm-ggml--read-uintle string offset 8) 11 52 1023))
                    ((member name '("i8" "i16" "i32" "i64"))
                     (let* ((bits (nl-llm-ggml--read-uintle string offset width))
                            (sign (ash 1 (1- (* width 8)))))
                       (float (if (/= 0 (logand bits sign))
                                  (- bits (ash 1 (* width 8))) bits))))
                    ((string= name "f16")
                     (nl-llm-ggml--ieee-to-float
                      (nl-llm-ggml--read-u16le string offset) 5 10 15))
                    ((string= name "f8_e4m3")
                     (nl-llm-ggml--ieee-to-float
                      (nl-llm-ggml--f8-e4m3-bits (aref string offset)) 8 23 127))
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
     ((string= name "f8_e4m3")
      (unless (= (length string) n) (error "Invalid F8_E4M3 byte count"))
      (let ((result (make-string (* n 4) 0)))
        (dotimes (i n)
          (nl-llm-ggml--write-u32le result (* i 4)
                                   (nl-llm-ggml--f8-e4m3-bits (aref string i))))
        (encode-coding-string result 'binary)))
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
                     "q5_0" "q5_1" "q8_0" "q8_1" "mxfp4" "nvfp4"
                     "tq1_0" "tq2_0" "ptq1_0" "iq4_nl" "iq4_xs" "q8_K" "q2_K" "q3_K" "q6_K"
                     "q4_K" "q5_K"))
      (nl-llm-ggml--vector-to-f32-string
       (nl-llm-ggml-decode type string n)))
     (t (error "Decoder not implemented for GGML type %s" name)))))

(defun nl-llm-ggml--f32-bits-to-half (bits)
  "Round IEEE binary32 BITS to binary16 using round-to-nearest-even."
  (let* ((sign (ash (logand bits #x80000000) -16))
         (exp (logand (ash bits -23) 255))
         (frac (logand bits #x7fffff)))
    (cond
     ((= exp 255) (logior sign #x7c00 (if (= frac 0) 0 #x0200)))
     ((> exp 142) (logior sign #x7c00))
     ((< exp 102) sign)
     ((< exp 113)
      (let* ((mant (logior frac #x800000))
             (shift (- 126 exp))
             (result (ash mant (- shift)))
             (remainder (logand mant (1- (ash 1 shift))))
             (half (ash 1 (1- shift))))
        (when (or (> remainder half) (and (= remainder half) (= (% result 2) 1)))
          (setq result (1+ result)))
        (logior sign result)))
     (t
      (let* ((he (- exp 112))
             (result (+ (ash he 10) (ash frac -13)))
             (remainder (logand frac #x1fff)))
        (when (or (> remainder #x1000)
                  (and (= remainder #x1000) (= (% result 2) 1)))
          (setq result (1+ result)))
        (logior sign result))))))

(cl-defun nl-llm-ggml-encode (type floats &optional imatrix)
  "Encode FLOATS using GGML TYPE; IMATRIX is reserved for weighted codecs."
  (when imatrix (error "IMATRIX encoding is not implemented for %s"
                       (nl-llm-ggml--type-name type)))
  (let* ((name (nl-llm-ggml--type-name type))
         (count (length floats)))
    (when (string= name "q4_0")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q4-0-reference floats)))
    (when (string= name "q4_1")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q4-1-reference floats)))
    (when (string= name "q5_0")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q5-0-reference floats)))
    (when (string= name "q5_1")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q5-1-reference floats)))
    (when (string= name "q2_0")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q2-0-reference floats)))
    (when (string= name "q1_0")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q1-0-reference floats)))
    (when (string= name "f8_e4m3")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-f8-e4m3-reference floats)))
    (when (string= name "mxfp4")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-mxfp4-reference floats)))
    (when (string= name "nvfp4")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-nvfp4-reference floats)))
    (when (string= name "tq2_0")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-tq2-0-reference floats)))
    (when (string= name "tq1_0")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-tq1-0-reference floats)))
    (when (string= name "ptq1_0")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-ptq1-0-reference floats)))
    (when (string= name "iq4_nl")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-iq4-nl-reference floats)))
    (when (string= name "q8_K")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q8-k-reference floats)))
    (when (string= name "q2_K")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q2-k-reference floats)))
    (when (string= name "q3_K")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q3-k-reference floats)))
    (when (string= name "q4_K")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q4-k-reference floats)))
    (when (string= name "q5_K")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q5-k-reference floats)))
    (when (string= name "q6_K")
      (cl-return-from nl-llm-ggml-encode
        (nl-llm-ggml--encode-q6-k-reference floats)))
    (when (member name '("q8_0" "q8_1"))
      (cl-return-from nl-llm-ggml-encode
        (with-no-warnings
          (nl-llm-ggml--encode-q8-reference type floats nil))))
    (when (string= name "f16")
      (cl-return-from nl-llm-ggml-encode
        (let ((result (make-string (* count 2) 0)))
          (dotimes (i count)
            (let ((bits (nl-llm-ggml--f32-bits-to-half
                         (nl-llm-ggml--float-to-f32-bits (aref floats i)))))
              (aset result (* i 2) (logand bits 255))
              (aset result (1+ (* i 2)) (ash bits -8))))
          (encode-coding-string result 'binary))))
    (when (string= name "bf16")
      (cl-return-from nl-llm-ggml-encode
        (let ((result (make-string (* count 2) 0)))
          (dotimes (i count)
            (let* ((f32 (nl-llm-ggml--float-to-f32-bits (aref floats i)))
                   (bits (logand
                          (ash (+ f32 #x7fff (logand (ash f32 -16) 1)) -16)
                          #xffff)))
              (aset result (* i 2) (logand bits 255))
              (aset result (1+ (* i 2)) (ash bits -8))))
          (encode-coding-string result 'binary))))
    (unless (member name '("q4_0" "q4_1" "q5_0" "q5_1" "q8_0" "q8_1"))
      (error "Encoder not implemented for GGML type %s" name))
    (unless (= (% count 32) 0)
      (error "%s input length must be a multiple of 32" name))
    (if (string= name "q4_0")
        (let ((result (make-string (* (/ count 32) 18) 0)) (src 0) (dst 0))
          (while (< src count)
            (let ((amax 0.0) (maximum 0.0) (j 0))
              (while (< j 32)
                (let ((value (aref floats (+ src j))))
                  (when (> (abs value) amax)
                    (setq amax (abs value) maximum value)))
                (setq j (1+ j)))
              (let* ((d (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits (/ maximum -8.0)) 8 23 127))
                     (half (nl-llm-ggml--f32-bits-to-half
                            (nl-llm-ggml--float-to-f32-bits d)))
                     (inverse (if (= d 0.0) 0.0
                                (nl-llm-ggml--ieee-to-float
                                 (nl-llm-ggml--float-to-f32-bits (/ 1.0 d)) 8 23 127))))
                (aset result dst (logand half 255))
                (aset result (1+ dst) (ash half -8))
                (dotimes (j 16)
                  (let* ((x0 (nl-llm-ggml--ieee-to-float
                              (nl-llm-ggml--float-to-f32-bits
                               (* (aref floats (+ src j)) inverse)) 8 23 127))
                         (x1 (nl-llm-ggml--ieee-to-float
                              (nl-llm-ggml--float-to-f32-bits
                               (* (aref floats (+ src 16 j)) inverse)) 8 23 127))
                         (q0 (min 15 (truncate (+ x0 8.5))))
                         (q1 (min 15 (truncate (+ x1 8.5)))))
                    (aset result (+ dst 2 j) (logior q0 (ash q1 4)))))
                (setq src (+ src 32) dst (+ dst 18))))
          (encode-coding-string result 'binary))
      (let* ((q8-1 (string= name "q8_1"))
           (stride (if q8-1 36 34))
           (result (make-string (* (/ count 32) stride) 0))
           (src 0) (dst 0))
      (while (< src count)
        (let ((amax 0.0) (j 0))
          (while (< j 32)
            (setq amax (max amax (abs (aref floats (+ src j))))
                  j (1+ j)))
          (let* ((bits (nl-llm-ggml--float-to-f32-bits (/ amax 127.0)))
                 (scale (nl-llm-ggml--ieee-to-float bits 8 23 127))
                 (half (nl-llm-ggml--f32-bits-to-half bits))
                 (inverse (if (= scale 0.0) 0.0
                            (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits
                              (/ 1.0 scale)) 8 23 127))))
            (aset result dst (logand half 255))
            (aset result (1+ dst) (ash half -8))
            (setq j 0)
            (let ((sum 0))
            (while (< j 32)
              (let* ((q (nl-llm-ggml--ieee-to-float
                         (nl-llm-ggml--float-to-f32-bits
                          (* (aref floats (+ src j)) inverse)) 8 23 127))
                     (rounded (if (< q 0) (- (floor (+ (- q) 0.5)))
                                (floor (+ q 0.5))))
                     (byte (logand rounded 255)))
                (aset result (+ dst (if q8-1 4 2) j) byte)
                (when q8-1
                  (setq sum (+ sum (if (>= byte 128) (- byte 256) byte)))))
              (setq j (1+ j)))
            (when q8-1
              (let* ((sum-f32 (nl-llm-ggml--ieee-to-float
                               (nl-llm-ggml--float-to-f32-bits (* sum scale))
                               8 23 127))
                     (sum-half (nl-llm-ggml--f32-bits-to-half
                                (nl-llm-ggml--float-to-f32-bits sum-f32))))
                (aset result (+ dst 2) (logand sum-half 255))
                (aset result (+ dst 3) (ash sum-half -8))))))
          (setq src (+ src 32) dst (+ dst stride))))
      (encode-coding-string result 'binary))))))

(defun nl-llm-ggml--encode-q8-reference (type floats &optional imatrix)
  "Encode FLOATS using GGML TYPE; IMATRIX is reserved for weighted codecs."
  (when imatrix (error "IMATRIX encoding is not implemented for %s"
                       (nl-llm-ggml--type-name type)))
  (let* ((name (nl-llm-ggml--type-name type))
         (count (length floats)))
    (unless (member name '("q8_0" "q8_1"))
      (error "Encoder not implemented for GGML type %s" name))
    (unless (= (% count 32) 0)
      (error "Q8_0 input length must be a multiple of 32"))
    (let* ((q8-1 (string= name "q8_1"))
           (stride (if q8-1 36 34))
           (result (make-string (* (/ count 32) stride) 0))
           (src 0) (dst 0))
      (while (< src count)
        (let ((amax 0.0) (j 0))
          (while (< j 32)
            (setq amax (max amax (abs (aref floats (+ src j))))
                  j (1+ j)))
          (let* ((bits (nl-llm-ggml--float-to-f32-bits (/ amax 127.0)))
                 (scale (nl-llm-ggml--ieee-to-float bits 8 23 127))
                 (half (nl-llm-ggml--f32-bits-to-half bits))
                 (inverse (if (= scale 0.0) 0.0
                            (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits
                              (/ 1.0 scale)) 8 23 127))))
            (aset result dst (logand half 255))
            (aset result (1+ dst) (ash half -8))
            (setq j 0)
            (let ((sum 0))
            (while (< j 32)
              (let* ((q (nl-llm-ggml--ieee-to-float
                         (nl-llm-ggml--float-to-f32-bits
                          (* (aref floats (+ src j)) inverse)) 8 23 127))
                     (rounded (if (< q 0) (- (floor (+ (- q) 0.5)))
                                (floor (+ q 0.5))))
                     (byte (logand rounded 255)))
                (aset result (+ dst (if q8-1 4 2) j) byte)
                (when q8-1
                  (setq sum (+ sum (if (>= byte 128) (- byte 256) byte)))))
              (setq j (1+ j)))
            (when q8-1
              (let* ((sum-f32 (nl-llm-ggml--ieee-to-float
                               (nl-llm-ggml--float-to-f32-bits (* sum scale))
                               8 23 127))
                     (sum-half (nl-llm-ggml--f32-bits-to-half
                                (nl-llm-ggml--float-to-f32-bits sum-f32))))
                (aset result (+ dst 2) (logand sum-half 255))
                (aset result (+ dst 3) (ash sum-half -8))))))
          (setq src (+ src 32) dst (+ dst stride))))
      (encode-coding-string result 'binary))))

(defun nl-llm-ggml--encode-q4-0-reference (floats)
  "Encode FLOATS as Q4_0 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 32) 18) 0)))
    (unless (= (% count 32) 0)
      (error "Q4_0 input length must be a multiple of 32"))
    (dotimes (block (/ count 32))
      (let ((src (* block 32)) (dst (* block 18)) (amax 0.0) (maximum 0.0))
        (dotimes (j 32)
          (let ((value (aref floats (+ (* block 32) j))))
            (when (> (abs value) amax)
              (setq amax (abs value) maximum value))))
        (let* ((d-bits (nl-llm-ggml--float-to-f32-bits (/ maximum -8.0)))
               (d (nl-llm-ggml--ieee-to-float d-bits 8 23 127))
               (half (nl-llm-ggml--f32-bits-to-half d-bits))
               (inverse (if (= d 0.0) 0.0
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ 1.0 d)) 8 23 127))))
          (aset result dst (logand half 255))
          (aset result (1+ dst) (ash half -8))
          (dotimes (j 16)
            (let* ((x0 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits
                         (* (aref floats (+ src j)) inverse)) 8 23 127))
                   (x1 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits
                         (* (aref floats (+ src 16 j)) inverse)) 8 23 127))
                   (f0 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits (+ x0 8.5)) 8 23 127))
                   (f1 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits (+ x1 8.5)) 8 23 127))
                   (q0 (min 15 (truncate f0)))
                   (q1 (min 15 (truncate f1))))
              (aset result (+ dst 2 j) (logior q0 (ash q1 4))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-q4-1-reference (floats)
  "Encode FLOATS as Q4_1 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 32) 20) 0)))
    (unless (= (% count 32) 0)
      (error "Q4_1 input length must be a multiple of 32"))
    (dotimes (block (/ count 32))
      (let ((src (* block 32)) (dst (* block 20))
            (minimum most-positive-fixnum) (maximum most-negative-fixnum))
        (dotimes (j 32)
          (let ((value (aref floats (+ src j))))
            (setq minimum (min minimum value) maximum (max maximum value))))
        (let* ((range (nl-llm-ggml--ieee-to-float
                       (nl-llm-ggml--float-to-f32-bits (- maximum minimum))
                       8 23 127))
               (d-bits (nl-llm-ggml--float-to-f32-bits (/ range 15.0)))
               (d (nl-llm-ggml--ieee-to-float d-bits 8 23 127))
               (d-half (nl-llm-ggml--f32-bits-to-half d-bits))
               (m-bits (nl-llm-ggml--float-to-f32-bits minimum))
               (m-half (nl-llm-ggml--f32-bits-to-half m-bits))
               (inverse (if (= d 0.0) 0.0
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ 1.0 d))
                           8 23 127))))
          (aset result dst (logand d-half 255))
          (aset result (1+ dst) (ash d-half -8))
          (aset result (+ dst 2) (logand m-half 255))
          (aset result (+ dst 3) (ash m-half -8))
          (dotimes (j 16)
            (let* ((v0 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits
                         (* (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits
                              (- (aref floats (+ src j)) minimum)) 8 23 127)
                            inverse)) 8 23 127))
                   (v1 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits
                         (* (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits
                              (- (aref floats (+ src 16 j)) minimum)) 8 23 127)
                            inverse)) 8 23 127))
                   (q0 (min 15 (truncate
                                (nl-llm-ggml--ieee-to-float
                                 (nl-llm-ggml--float-to-f32-bits (+ v0 0.5))
                                 8 23 127))))
                   (q1 (min 15 (truncate
                                (nl-llm-ggml--ieee-to-float
                                 (nl-llm-ggml--float-to-f32-bits (+ v1 0.5))
                                 8 23 127)))))
              (aset result (+ dst 4 j) (logior q0 (ash q1 4))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-q5-0-reference (floats)
  "Encode FLOATS as Q5_0 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 32) 22) 0)))
    (unless (= (% count 32) 0)
      (error "Q5_0 input length must be a multiple of 32"))
    (dotimes (block (/ count 32))
      (let ((src (* block 32)) (dst (* block 22)) (amax 0.0) (maximum 0.0))
        (dotimes (j 32)
          (let ((value (aref floats (+ src j))))
            (when (> (abs value) amax)
              (setq amax (abs value) maximum value))))
        (let* ((d-bits (nl-llm-ggml--float-to-f32-bits (/ maximum -16.0)))
               (d (nl-llm-ggml--ieee-to-float d-bits 8 23 127))
               (half (nl-llm-ggml--f32-bits-to-half d-bits))
               (inverse (if (= d 0.0) 0.0
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ 1.0 d)) 8 23 127)))
               (qh 0))
          (aset result dst (logand half 255))
          (aset result (1+ dst) (ash half -8))
          (dotimes (j 16)
            (let* ((x0 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits (* (aref floats (+ src j)) inverse)) 8 23 127))
                   (x1 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits (* (aref floats (+ src 16 j)) inverse)) 8 23 127))
                   (q0 (min 31 (truncate
                                (nl-llm-ggml--ieee-to-float
                                 (nl-llm-ggml--float-to-f32-bits (+ x0 16.5)) 8 23 127))))
                   (q1 (min 31 (truncate
                                (nl-llm-ggml--ieee-to-float
                                 (nl-llm-ggml--float-to-f32-bits (+ x1 16.5)) 8 23 127))))
                   (out (+ dst 6 j)))
              (setq qh (logior qh (ash (ash (logand q0 16) -4) j)
                               (ash (ash (logand q1 16) -4) (+ 16 j))))
              (aset result out (logior (logand q0 15) (ash (logand q1 15) 4)))))
          (dotimes (j 4)
            (aset result (+ dst 2 j) (logand (ash qh (* -8 j)) 255))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-q5-1-reference (floats)
  "Encode FLOATS as Q5_1 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 32) 24) 0)))
    (unless (= (% count 32) 0)
      (error "Q5_1 input length must be a multiple of 32"))
    (dotimes (block (/ count 32))
      (let ((src (* block 32)) (dst (* block 24))
            (minimum 3.402823466e38) (maximum -3.402823466e38))
        (dotimes (j 32)
          (let ((value (aref floats (+ src j))))
            (when (< value minimum) (setq minimum value))
            (when (> value maximum) (setq maximum value))))
        (let* ((range (nl-llm-ggml--ieee-to-float
                       (nl-llm-ggml--float-to-f32-bits (- maximum minimum)) 8 23 127))
               (d-bits (nl-llm-ggml--float-to-f32-bits (/ range 31.0)))
               (d (nl-llm-ggml--ieee-to-float d-bits 8 23 127))
               (d-half (nl-llm-ggml--f32-bits-to-half d-bits))
               (m-half (nl-llm-ggml--f32-bits-to-half
                        (nl-llm-ggml--float-to-f32-bits minimum)))
               (inverse (if (= d 0.0) 0.0
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ 1.0 d)) 8 23 127)))
               (qh 0))
          (aset result dst (logand d-half 255))
          (aset result (1+ dst) (ash d-half -8))
          (aset result (+ dst 2) (logand m-half 255))
          (aset result (+ dst 3) (ash m-half -8))
          (dotimes (j 16)
            (let* ((x0 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits
                         (* (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits
                              (- (aref floats (+ src j)) minimum)) 8 23 127)
                            inverse)) 8 23 127))
                   (x1 (nl-llm-ggml--ieee-to-float
                        (nl-llm-ggml--float-to-f32-bits
                         (* (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits
                              (- (aref floats (+ src 16 j)) minimum)) 8 23 127)
                            inverse)) 8 23 127))
                   (q0 (min 31 (truncate
                                (nl-llm-ggml--ieee-to-float
                                 (nl-llm-ggml--float-to-f32-bits (+ x0 0.5)) 8 23 127))))
                   (q1 (min 31 (truncate
                                (nl-llm-ggml--ieee-to-float
                                 (nl-llm-ggml--float-to-f32-bits (+ x1 0.5)) 8 23 127)))))
              (setq qh (logior qh (ash (ash (logand q0 16) -4) j)
                               (ash (ash (logand q1 16) -4) (+ 16 j))))
              (aset result (+ dst 8 j)
                    (logior (logand q0 15) (ash (logand q1 15) 4)))))
          (dotimes (j 4)
            (aset result (+ dst 4 j) (logand (ash qh (* -8 j)) 255))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-q2-0-reference (floats)
  "Encode FLOATS as Q2_0 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 64) 18) 0)))
    (unless (= (% count 64) 0)
      (error "Q2_0 input length must be a multiple of 64"))
    (dotimes (block (/ count 64))
      (let ((src (* block 64)) (dst (* block 18)) (amax 0.0))
        (dotimes (j 64) (setq amax (max amax (abs (aref floats (+ src j))))))
        (let* ((d-bits (nl-llm-ggml--float-to-f32-bits amax))
               (half (nl-llm-ggml--f32-bits-to-half d-bits))
               (inverse (if (= amax 0.0) 0.0
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ 1.0 amax)) 8 23 127))))
          (aset result dst (logand half 255))
          (aset result (1+ dst) (ash half -8))
          (dotimes (j 64)
            (let* ((w (nl-llm-ggml--ieee-to-float
                       (nl-llm-ggml--float-to-f32-bits
                        (* (aref floats (+ src j)) inverse)) 8 23 127))
                   (q0 (if (< w 0.0) (ceiling (- w 0.5)) (floor (+ w 0.5))))
                   (q (max 0 (min 3 (1+ q0))))
                   (offset (+ dst 2 (/ j 4)))
                   (shift (* (% j 4) 2)))
              (aset result offset
                    (logior (aref result offset) (ash q shift))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-q1-0-reference (floats)
  "Encode FLOATS as Q1_0 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 128) 18) 0)))
    (unless (= (% count 128) 0)
      (error "Q1_0 input length must be a multiple of 128"))
    (dotimes (block (/ count 128))
      (let ((src (* block 128)) (dst (* block 18)) (sum 0.0))
        (dotimes (j 128)
          (setq sum (nl-llm-ggml--ieee-to-float
                     (nl-llm-ggml--float-to-f32-bits
                      (+ sum (abs (aref floats (+ src j))))) 8 23 127)))
        (let ((half (nl-llm-ggml--f32-bits-to-half
                     (nl-llm-ggml--float-to-f32-bits (/ sum 128.0)))))
          (aset result dst (logand half 255))
          (aset result (1+ dst) (ash half -8))
          (dotimes (j 128)
            (when (>= (aref floats (+ src j)) 0.0)
              (let* ((offset (+ dst 2 (/ j 8)))
                     (bit (ash 1 (% j 8))))
                (aset result offset (logior (aref result offset) bit))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-f8-e4m3-reference (floats)
  "Encode FLOATS as saturating OCP E4M3 bytes following llama.cpp b13726."
  (let ((result (make-string (length floats) 0)))
    (dotimes (i (length floats))
      (let* ((bits (nl-llm-ggml--float-to-f32-bits (aref floats i)))
             (sign (if (/= 0 (logand bits #x80000000)) #x80 0))
             (absolute (abs (nl-llm-ggml--ieee-to-float bits 8 23 127)))
             (encoded
              (cond
               ((not (= absolute absolute)) #x7f)
               ((= absolute 0.0) sign)
               ((>= absolute 448.0) (logior sign #x7e))
               ((< absolute 0.015625)
                (logior sign (round
                              (nl-llm-ggml--ieee-to-float
                               (nl-llm-ggml--float-to-f32-bits (* absolute 512.0))
                               8 23 127))))
               (t
                (let* ((abs-bits (logand bits #x7fffffff))
                       (exponent (- (ash abs-bits -23) 127))
                       (mantissa (+ 1.0 (/ (logand abs-bits #x7fffff) 8388608.0)))
                       (encoded-exp (+ exponent 7))
                       (encoded-man (round
                                     (nl-llm-ggml--ieee-to-float
                                      (nl-llm-ggml--float-to-f32-bits
                                       (* (- mantissa 1.0) 8.0)) 8 23 127))))
                  (when (= encoded-man 8)
                    (setq encoded-man 0 encoded-exp (1+ encoded-exp)))
                  (when (or (> encoded-exp 15)
                            (and (= encoded-exp 15) (> encoded-man 6)))
                    (setq encoded-exp 15 encoded-man 6))
                  (logior sign (ash encoded-exp 3) encoded-man))))))
        (aset result i encoded)))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-mxfp4-reference (floats)
  "Encode FLOATS as MXFP4 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 32) 17) 0))
         (codes [0 1 2 3 4 6 8 12 0 -1 -2 -3 -4 -6 -8 -12]))
    (unless (= (% count 32) 0)
      (error "MXFP4 input length must be a multiple of 32"))
    (dotimes (block (/ count 32))
      (let ((src (* block 32)) (dst (* block 17)) (amax 0.0))
        (dotimes (j 32) (setq amax (max amax (abs (aref floats (+ src j))))))
        (let* ((bits (nl-llm-ggml--float-to-f32-bits amax))
               (raw-exp (logand (ash bits -23) 255))
               (exp (if (= raw-exp 0) -126 (- raw-exp 127)))
               (e (if (= amax 0.0) 0 (+ exp 125)))
               (scale-bits (if (< e 2) (ash #x00200000 e) (ash (1- e) 23)))
               (scale (nl-llm-ggml--ieee-to-float scale-bits 8 23 127)))
          (aset result dst e)
          (dotimes (j 16)
            (let ((q0 0) (q1 0) (best0 3.402823466e38) (best1 3.402823466e38))
              (dotimes (q 16)
                (let* ((candidate (nl-llm-ggml--ieee-to-float
                                   (nl-llm-ggml--float-to-f32-bits
                                    (* (aref codes q) scale)) 8 23 127))
                       (err0 (abs (- candidate (aref floats (+ src j)))))
                       (err1 (abs (- candidate (aref floats (+ src 16 j))))))
                  (when (< err0 best0) (setq best0 err0 q0 q))
                  (when (< err1 best1) (setq best1 err1 q1 q))))
              (aset result (+ dst 1 j) (logior q0 (ash q1 4))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-nvfp4-reference (floats)
  "Encode FLOATS as NVFP4 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 64) 36) 0))
         (codes [0 1 2 3 4 6 8 12 0 -1 -2 -3 -4 -6 -8 -12]))
    (unless (= (% count 64) 0)
      (error "NVFP4 input length must be a multiple of 64"))
    (dotimes (block (/ count 64))
      (let ((src (* block 64)) (dst (* block 36)))
        (dotimes (sub 4)
          (let ((base (+ src (* sub 16))) (amax 0.0))
            (dotimes (j 16) (setq amax (max amax (abs (aref floats (+ base j))))))
            (let* ((scale-in (nl-llm-ggml--ieee-to-float
                              (nl-llm-ggml--float-to-f32-bits (/ amax 6.0)) 8 23 127))
                   (scale-bits (nl-llm-ggml--float-to-f32-bits scale-in))
                   (raw-exp (logand (ash scale-bits -23) 255))
                   (exponent (- raw-exp 127))
                   (ue-exp (+ exponent 7))
                   (ue (cond
                        ((<= scale-in 0.0) 0)
                        ((<= ue-exp 0)
                         (min 7 (max 0 (floor (+ (* scale-in 512.0) 0.5)))))
                        ((>= ue-exp 15) #x7e)
                        (t
                         (let ((mant (+ (logand (ash scale-bits -20) 7)
                                        (logand (ash scale-bits -19) 1))))
                           (if (> mant 7)
                               (if (>= (1+ ue-exp) 15) #x7e (ash (1+ ue-exp) 3))
                             (logior (ash ue-exp 3) mant))))))
                   (ue-raw-exp (logand (ash ue -3) 15))
                   (ue-man (logand ue 7))
                   (scale (if (= ue 0) 0.0
                            (* (if (= ue-raw-exp 0)
                                   (/ ue-man 512.0)
                                 (* (+ 1.0 (/ ue-man 8.0))
                                    (expt 2.0 (- ue-raw-exp 7))))
                               0.5))))
              (aset result (+ dst sub) ue)
              (dotimes (j 8)
                (let ((q0 0) (q1 0) (best0 3.402823466e38) (best1 3.402823466e38))
                  (dotimes (q 16)
                    (let* ((candidate (nl-llm-ggml--ieee-to-float
                                       (nl-llm-ggml--float-to-f32-bits
                                        (* (aref codes q) scale)) 8 23 127))
                           (err0 (abs (- candidate (aref floats (+ base j)))))
                           (err1 (abs (- candidate (aref floats (+ base 8 j))))))
                      (when (< err0 best0) (setq best0 err0 q0 q))
                      (when (< err1 best1) (setq best1 err1 q1 q))))
                  (aset result (+ dst 4 (* sub 8) j) (logior q0 (ash q1 4))))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-tq2-0-reference (floats)
  "Encode FLOATS as TQ2_0 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 256) 66) 0)))
    (unless (= (% count 256) 0)
      (error "TQ2_0 input length must be a multiple of 256"))
    (dotimes (block (/ count 256))
      (let ((src (* block 256)) (dst (* block 66)) (amax 0.0))
        (dotimes (j 256) (setq amax (max amax (abs (aref floats (+ src j))))))
        (let* ((half (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits amax)))
               (inverse (if (= amax 0.0) 0.0
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ 1.0 amax)) 8 23 127))))
          (aset result (+ dst 64) (logand half 255))
          (aset result (+ dst 65) (ash half -8))
          (dotimes (chunk 2)
            (dotimes (m 32)
              (let ((packed 0))
                (dotimes (plane 4)
                  (let* ((w (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits
                              (* (aref floats (+ src (* chunk 128) m (* plane 32)))
                                 inverse)) 8 23 127))
                         (rounded (if (< w 0.0) (ceiling (- w 0.5))
                                    (floor (+ w 0.5))))
                         (q (logand (1+ rounded) 3)))
                    (setq packed (logior packed (ash q (* plane 2)))))
                (aset result (+ dst (* chunk 32) m) packed))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-tq1-0-reference (floats)
  "Encode FLOATS as TQ1_0 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 256) 54) 0)))
    (unless (= (% count 256) 0)
      (error "TQ1_0 input length must be a multiple of 256"))
    (dotimes (block (/ count 256))
      (let ((src (* block 256)) (dst (* block 54)) (amax 0.0))
        (dotimes (j 256) (setq amax (max amax (abs (aref floats (+ src j))))))
        (let* ((half (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits amax)))
               (inverse (if (= amax 0.0) 0.0
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ 1.0 amax)) 8 23 127))))
          (dotimes (group 48)
            (let* ((start (if (< group 32) 0 160))
                   (column (if (< group 32) group (- group 32)))
                   (packed 0))
              (dotimes (n 5)
                (let* ((index (if (< group 32)
                                  (+ column (* n 32))
                                (+ start column (* n 16))))
                       (w (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits
                            (* (aref floats (+ src index)) inverse)) 8 23 127))
                       (rounded (if (< w 0.0) (ceiling (- w 0.5))
                                  (floor (+ w 0.5))))
                       (trit (max 0 (min 2 (1+ rounded)))))
                  (setq packed (+ (* packed 3) trit))))
              (aset result (+ dst group)
                    (/ (+ (* packed 256) 242) 243))))
          (dotimes (byte 4)
            (let ((packed 0))
              (dotimes (m 4)
                (let* ((index (+ 240 byte (* m 4)))
                       (w (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits
                            (* (aref floats (+ src index)) inverse)) 8 23 127))
                       (rounded (if (< w 0.0) (ceiling (- w 0.5))
                                  (floor (+ w 0.5)))))
                  (setq packed (+ (* packed 3) (max 0 (min 2 (1+ rounded)))))))
              (setq packed (* packed 3))
              (aset result (+ dst 48 byte) (/ (+ (* packed 256) 242) 243))))
          (aset result (+ dst 52) (logand half 255))
          (aset result (+ dst 53) (ash half -8)))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-ptq1-0-reference (floats)
  "Encode FLOATS as PTQ1_0 blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 128) 28) 0)))
    (unless (= (% count 128) 0)
      (error "PTQ1_0 input length must be a multiple of 128"))
    (dotimes (block (/ count 128))
      (let ((src (* block 128)) (dst (* block 28)) (amax 0.0))
        (dotimes (j 128) (setq amax (max amax (abs (aref floats (+ src j))))))
        (let* ((half (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits amax)))
               (inverse (if (= amax 0.0) 0.0
                          (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ 1.0 amax)) 8 23 127))))
          (dolist (spec '((0 16 5 0) (16 8 5 80)))
            (let ((output (nth 0 spec)) (width (nth 1 spec))
                  (inputs (nth 2 spec)) (input-base (nth 3 spec)))
              (dotimes (column width)
                (let ((packed 0))
                  (dotimes (plane inputs)
                    (let* ((w (nl-llm-ggml--ieee-to-float
                               (nl-llm-ggml--float-to-f32-bits
                                (* (aref floats (+ src input-base column
                                                  (* plane width))) inverse))
                               8 23 127))
                           (rounded (if (< w 0.0) (ceiling (- w 0.5))
                                      (floor (+ w 0.5)))))
                      (setq packed (+ (* packed 3) (max 0 (min 2 (1+ rounded)))))))
                  (aset result (+ dst output column)
                        (/ (+ (* packed 256) 242) 243)))))
          (dotimes (byte 2)
            (let ((packed 0))
              (dotimes (m 4)
                (let* ((w (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits
                            (* (aref floats (+ src 120 byte (* m 2))) inverse))
                           8 23 127))
                       (rounded (if (< w 0.0) (ceiling (- w 0.5))
                                  (floor (+ w 0.5)))))
                  (setq packed (+ (* packed 3) (max 0 (min 2 (1+ rounded)))))))
              (setq packed (* packed 3))
              (aset result (+ dst 24 byte) (/ (+ (* packed 256) 242) 243))))
          (aset result (+ dst 26) (logand half 255))
          (aset result (+ dst 27) (ash half -8))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-iq4-nl-reference (floats)
  "Encode FLOATS as IQ4_NL blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 32) 18) 0))
         (mid (make-vector 15 0.0))
         (values nl-llm-ggml--iq4-nl-values))
    (unless (= (% count 32) 0)
      (error "IQ4_NL input length must be a multiple of 32"))
    (dotimes (i 15)
      (aset mid i (* 0.5 (+ (aref values i) (aref values (1+ i))))))
    (dotimes (block (/ count 32))
      (let ((src (* block 32)) (dst (* block 18)) (maximum 0.0) (amax 0.0)
            (quantized (make-vector 32 0)) (scale 0.0))
        (dotimes (j 32)
          (let ((v (aref floats (+ src j))))
            (when (> (abs v) amax) (setq amax (abs v) maximum v))))
        (when (> amax 1e-15)
          (let* ((initial (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ maximum -127.0))
                           8 23 127))
                 (initial-inverse (nl-llm-ggml--ieee-to-float
                                   (nl-llm-ggml--float-to-f32-bits (/ 1.0 initial))
                                   8 23 127))
                (sqx 0.0) (sq2 0.0))
            (dotimes (j 32)
              (let* ((x (aref floats (+ src j)))
                     (scaled (nl-llm-ggml--ieee-to-float
                              (nl-llm-ggml--float-to-f32-bits (* initial-inverse x))
                              8 23 127))
                     (index 15))
                (dotimes (k 15) (when (< scaled (aref mid k)) (setq index (1- index))))
                (aset quantized j index)
                (let* ((weight (nl-llm-ggml--ieee-to-float
                                (nl-llm-ggml--float-to-f32-bits (* x x)) 8 23 127))
                       (q (aref values index))
                       (wq (nl-llm-ggml--ieee-to-float
                            (nl-llm-ggml--float-to-f32-bits (* weight q)) 8 23 127))
                       (wq2 (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits (* weight q)) 8 23 127))
                       (wqq (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits (* wq2 q)) 8 23 127)))
                  (setq sqx (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits (+ sqx (* wq x)))
                             8 23 127)
                        sq2 (nl-llm-ggml--ieee-to-float
                             (nl-llm-ggml--float-to-f32-bits (+ sq2 wqq)) 8 23 127))))
            (when (> sq2 0.0)
              (setq scale (nl-llm-ggml--ieee-to-float
                           (nl-llm-ggml--float-to-f32-bits (/ sqx sq2)) 8 23 127))))))
        (let ((half (nl-llm-ggml--f32-bits-to-half
                     (nl-llm-ggml--float-to-f32-bits scale))))
          (aset result dst (logand half 255))
          (aset result (1+ dst) (ash half -8)))
        (dotimes (j 16)
          (aset result (+ dst 2 j)
                (logior (aref quantized j) (ash (aref quantized (+ j 16)) 4))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-q8-k-reference (floats)
  "Encode FLOATS as Q8_K blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 256) 292) 0)))
    (unless (= (% count 256) 0)
      (error "Q8_K input length must be a multiple of 256"))
    (dotimes (block (/ count 256))
      (let ((src (* block 256)) (dst (* block 292)) (amax 0.0) (maximum 0.0))
        (dotimes (j 256)
          (let ((v (aref floats (+ src j))))
            (when (> (abs v) amax) (setq amax (abs v) maximum v))))
        (let ((iscale (if (= amax 0.0) 0.0
                        (nl-llm-ggml--ieee-to-float
                         (nl-llm-ggml--float-to-f32-bits (/ -127.0 maximum))
                         8 23 127)))
              (sum-bytes (make-vector 16 0)))
          (nl-llm-ggml--write-u32le result dst
                                    (nl-llm-ggml--float-to-f32-bits
                                     (if (= iscale 0.0) 0.0 (/ 1.0 iscale))))
          (dotimes (j 256)
            (let* ((x (nl-llm-ggml--ieee-to-float
                       (nl-llm-ggml--float-to-f32-bits
                        (* iscale (aref floats (+ src j)))) 8 23 127))
                   (q (if (= iscale 0.0) 0 (min 127 (round x))))
                   (byte (logand q 255))
                   (group (/ j 16)))
              (aset result (+ dst 4 j) byte)
              (aset sum-bytes group (+ (aref sum-bytes group) q))))
          (dotimes (group 16)
            (let ((sum (aref sum-bytes group)) (offset (+ dst 260 (* group 2))))
              (aset result offset (logand sum 255))
              (aset result (1+ offset) (logand (ash sum -8) 255)))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--round-f32 (value)
  "Round VALUE to IEEE binary32 and back to an Elisp float."
  (nl-llm-ggml--ieee-to-float
   (nl-llm-ggml--float-to-f32-bits value) 8 23 127))

(defun nl-llm-ggml--nearest-int-f32 (value)
  "Round binary32 VALUE like llama.cpp nearest_int."
  (let ((bits (nl-llm-ggml--float-to-f32-bits
               (nl-llm-ggml--round-f32
                (+ (nl-llm-ggml--round-f32 value) 12582912.0)))))
    (- (logand bits #x007fffff) #x00400000)))

(defun nl-llm-ggml--make-q3-quants-reference (floats start)
  "Return b13726 Q3_K scale and 16 signed 3-bit lane values."
  (let ((maximum 0.0) (amax 0.0) (lanes (make-vector 16 0)))
    (dotimes (i 16)
      (let ((x (aref floats (+ start i))))
        (when (> (abs x) amax)
          (setq amax (abs x) maximum x))))
    (if (< amax 1e-15)
        (vector 0.0 lanes)
      (let ((iscale (nl-llm-ggml--round-f32 (/ -4.0 maximum)))
            (sum-lx 0.0) (sum-l2 0.0))
        (dotimes (i 16)
          (let* ((x (aref floats (+ start i)))
                 (q (max -4 (min 3 (nl-llm-ggml--nearest-int-f32
                                    (nl-llm-ggml--round-f32 (* iscale x))))))
                 (w (nl-llm-ggml--round-f32 (* x x)))
                 (wx (nl-llm-ggml--round-f32 (* w x))))
            (aset lanes i q)
            (setq sum-lx (nl-llm-ggml--round-f32
                          (+ sum-lx (nl-llm-ggml--round-f32 (* wx q))))
                  sum-l2 (nl-llm-ggml--round-f32
                          (+ sum-l2 (nl-llm-ggml--round-f32
                                     (* (nl-llm-ggml--round-f32 (* w q)) q)))))))
        (let ((itry 0) (done nil))
          (while (and (< itry 5) (not done))
            (let ((changed 0))
              (dotimes (i 16)
                (let* ((x (aref floats (+ start i)))
                       (w (nl-llm-ggml--round-f32 (* x x)))
                       (wx (nl-llm-ggml--round-f32 (* w x)))
                       (old (aref lanes i))
                       (slx (nl-llm-ggml--round-f32
                             (- sum-lx (nl-llm-ggml--round-f32 (* wx old)))))
                       (sl2 (nl-llm-ggml--round-f32
                             (- sum-l2
                                (nl-llm-ggml--round-f32
                                 (* (nl-llm-ggml--round-f32 (* w old)) old))))))
                  (when (> slx 0.0)
                    (let ((q (max -4 (min 3
                                          (nl-llm-ggml--nearest-int-f32
                                           (nl-llm-ggml--round-f32
                                            (/ (nl-llm-ggml--round-f32 (* x sl2))
                                               slx)))))))
                      (unless (= q old)
                        (let* ((new-slx
                                (nl-llm-ggml--round-f32
                                 (+ slx (nl-llm-ggml--round-f32 (* wx q)))))
                               (new-sl2
                                (nl-llm-ggml--round-f32
                                 (+ sl2
                                    (nl-llm-ggml--round-f32
                                     (* (nl-llm-ggml--round-f32 (* w q)) q)))))
                               (lhs (nl-llm-ggml--round-f32
                                     (* (nl-llm-ggml--round-f32 (* new-slx new-slx))
                                        sum-l2)))
                               (rhs (nl-llm-ggml--round-f32
                                     (* (nl-llm-ggml--round-f32 (* sum-lx sum-lx))
                                        new-sl2))))
                          (when (and (> new-sl2 0.0) (> lhs rhs))
                            (aset lanes i q)
                            (setq sum-lx new-slx sum-l2 new-sl2
                                  changed (1+ changed)))))))))
              (setq done (= changed 0)))
            (setq itry (1+ itry))))
        (dotimes (i 16) (aset lanes i (+ (aref lanes i) 4)))
        (vector (if (> sum-l2 0.0)
                    (nl-llm-ggml--round-f32 (/ sum-lx sum-l2)) 0.0)
                lanes)))))

(defun nl-llm-ggml--make-qkx2-quants-reference (floats start weights-out)
  "Return the b13726 Q2_K group scale, minimum, and 16 2-bit codes."
  (let ((minimum (aref floats start)) (maximum (aref floats start))
        (sum-w 0.0) (sum-x 0.0) (l (make-vector 16 0))
        (laux (make-vector 16 0)) (scale 0.0) (best-error 0.0))
    (dotimes (i 16)
      (let* ((x (aref floats (+ start i)))
             (weight (abs x)))
        (aset weights-out i weight)
        (when (< x minimum) (setq minimum x))
        (when (> x maximum) (setq maximum x))
        (setq sum-w (nl-llm-ggml--round-f32 (+ sum-w weight))
              sum-x (nl-llm-ggml--round-f32 (+ sum-x
                                              (nl-llm-ggml--round-f32 (* weight x)))))))
    (when (> minimum 0.0) (setq minimum 0.0))
    (if (= maximum minimum)
        (vector 0.0 (* -1.0 minimum) l)
      (let* ((range (nl-llm-ggml--round-f32 (- maximum minimum)))
             (iscale (nl-llm-ggml--round-f32 (/ 3.0 range))))
        (setq scale (nl-llm-ggml--round-f32 (/ 1.0 iscale)))
        (dotimes (i 16)
          (let* ((x (aref floats (+ start i)))
                 (delta (nl-llm-ggml--round-f32 (- x minimum)))
                 (q (max 0 (min 3 (nl-llm-ggml--nearest-int-f32
                                    (nl-llm-ggml--round-f32 (* iscale delta))))))
                 (difference (nl-llm-ggml--round-f32
                              (- (nl-llm-ggml--round-f32
                                  (+ (nl-llm-ggml--round-f32 (* scale q)) minimum)) x))))
            (aset l i q)
            (setq best-error (nl-llm-ggml--round-f32
                              (+ best-error
                                 (nl-llm-ggml--round-f32
                                  (* (aref weights-out i) (abs difference))))))))
        (dotimes (step 16)
          (let* ((step-scale (nl-llm-ggml--round-f32 (* 0.1 step)))
                 (step-offset (nl-llm-ggml--round-f32 (+ -0.5 step-scale)))
                 (step-limit (nl-llm-ggml--round-f32 (+ step-offset 3.0)))
                 (iscale (nl-llm-ggml--round-f32
                          (/ step-limit
                             (nl-llm-ggml--round-f32 (- maximum minimum)))))
                 (sum-l 0.0) (sum-l2 0.0) (sum-xl 0.0))
            (dotimes (i 16)
              (let* ((x (aref floats (+ start i)))
                     (q (max 0 (min 3 (nl-llm-ggml--nearest-int-f32
                                        (nl-llm-ggml--round-f32
                                         (* iscale
                                            (nl-llm-ggml--round-f32 (- x minimum))))))))
                     (w (aref weights-out i))
                     (wl (nl-llm-ggml--round-f32 (* w q)))
                     (wll (nl-llm-ggml--round-f32 (* wl q)))
                     (wlx (nl-llm-ggml--round-f32 (* wl x))))
                (aset laux i q)
                (setq sum-l (nl-llm-ggml--round-f32 (+ sum-l wl))
                      sum-l2 (nl-llm-ggml--round-f32 (+ sum-l2 wll))
                      sum-xl (nl-llm-ggml--round-f32 (+ sum-xl wlx))))
            (let* ((d (nl-llm-ggml--round-f32
                       (- (nl-llm-ggml--round-f32 (* sum-w sum-l2))
                          (nl-llm-ggml--round-f32 (* sum-l sum-l)))))
                   (new-scale 0.0) (new-min 0.0))
              (when (> d 0.0)
                (setq new-scale
                      (nl-llm-ggml--round-f32
                       (/ (nl-llm-ggml--round-f32
                           (- (nl-llm-ggml--round-f32 (* sum-w sum-xl))
                              (nl-llm-ggml--round-f32 (* sum-x sum-l)))) d))
                      new-min
                      (nl-llm-ggml--round-f32
                       (/ (nl-llm-ggml--round-f32
                           (- (nl-llm-ggml--round-f32 (* sum-l2 sum-x))
                              (nl-llm-ggml--round-f32 (* sum-l sum-xl)))) d)))
                (when (> new-min 0.0)
                  (setq new-min 0.0
                        new-scale (nl-llm-ggml--round-f32 (/ sum-xl sum-l2))))
                (let ((error-sum 0.0))
                  (dotimes (i 16)
                    (let* ((x (aref floats (+ start i)))
                           (difference (nl-llm-ggml--round-f32
                                        (- (nl-llm-ggml--round-f32
                                            (+ (nl-llm-ggml--round-f32
                                                (* new-scale (aref laux i))) new-min))
                                           x)))
                           (weighted (nl-llm-ggml--round-f32
                                      (* (aref weights-out i) (abs difference)))))
                      (setq error-sum (nl-llm-ggml--round-f32 (+ error-sum weighted)))))
                  (when (< error-sum best-error)
                    (setq best-error error-sum scale new-scale minimum new-min)
                    (dotimes (i 16) (aset l i (aref laux i))))))))))
        (vector scale (* -1.0 minimum) l)))))

(defun nl-llm-ggml--encode-q2-k-reference (floats)
  "Encode FLOATS as Q2_K blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 256) 84) 0)))
    (unless (= (% count 256) 0)
      (error "Q2_K input length must be a multiple of 256"))
    (dotimes (block (/ count 256))
      (let ((src (* block 256)) (dst (* block 84))
            (scales (make-vector 16 0)) (mins (make-vector 16 0.0))
            (group-scales (make-vector 16 0.0)) (weights (make-vector 16 0.0))
            (codes (make-vector 256 0)) (max-scale 0.0) (max-min 0.0))
        (dotimes (group 16)
          (let* ((solution (nl-llm-ggml--make-qkx2-quants-reference
                            floats (+ src (* group 16)) weights))
                 (scale (aref solution 0)) (minimum (aref solution 1))
                 (group-codes (aref solution 2)))
            (aset group-scales group scale)
            (aset mins group minimum)
            (setq max-scale (max max-scale scale) max-min (max max-min minimum))
            (dotimes (i 16) (aset codes (+ (* group 16) i) (aref group-codes i)))))
        (let ((iscale (if (> max-scale 0.0)
                          (nl-llm-ggml--round-f32 (/ 15.0 max-scale)) 0.0))
              (imin (if (> max-min 0.0)
                        (nl-llm-ggml--round-f32 (/ 15.0 max-min)) 0.0)))
          (dotimes (group 16)
            (let* ((a (if (= iscale 0.0) 0 (max 0 (min 15 (nl-llm-ggml--nearest-int-f32
                       (nl-llm-ggml--round-f32 (* iscale (aref group-scales group))))))))
                   (b (if (= imin 0.0) 0 (max 0 (min 15 (nl-llm-ggml--nearest-int-f32
                       (nl-llm-ggml--round-f32 (* imin (aref mins group)))))))))
              (aset scales group (logior a (ash b 4)))))
          (let* ((d (if (= iscale 0.0) 0.0
                      (nl-llm-ggml--round-f32 (/ max-scale 15.0))))
                 (dm (if (= imin 0.0) 0.0
                       (nl-llm-ggml--round-f32 (/ max-min 15.0))))
                 (dh (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits d)))
                 (mh (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits dm)))
                 (decoded-d (nl-llm-ggml--ieee-to-float dh 5 10 15))
                 (decoded-m (nl-llm-ggml--ieee-to-float mh 5 10 15)))
            (dotimes (group 16)
              (let* ((sb (aref scales group))
                     (gd (nl-llm-ggml--round-f32 (* decoded-d (logand sb 15))))
                     (gm (nl-llm-ggml--round-f32 (* decoded-m (ash sb -4)))))
                (dotimes (i 16)
                  (let* ((v (aref floats (+ src (* group 16) i)))
                         (q (if (= gd 0.0) 0
                              (max 0 (min 3 (nl-llm-ggml--nearest-int-f32
                               (nl-llm-ggml--round-f32
                                (/ (nl-llm-ggml--round-f32 (+ v gm)) gd))))))))
                    (aset codes (+ (* group 16) i) q))))
            (dotimes (j 16) (aset result (+ dst j) (aref scales j)))
            (dotimes (chunk 2)
              (dotimes (j 32)
                (let ((packed 0))
                  (dotimes (plane 4)
                    (setq packed (logior packed
                                         (ash (aref codes (+ (* chunk 128) j (* plane 32)))
                                              (* plane 2))))
                  (aset result (+ dst 16 (* chunk 32) j) packed))))
            (aset result (+ dst 80) (logand dh 255))
            (aset result (+ dst 81) (ash dh -8))
            (aset result (+ dst 82) (logand mh 255))
            (aset result (+ dst 83) (ash mh -8))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-q3-k-reference (floats)
  "Encode FLOATS as Q3_K blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 256) 110) 0)))
    (unless (= (% count 256) 0)
      (error "Q3_K input length must be a multiple of 256"))
    (dotimes (block (/ count 256))
      (let ((src (* block 256)) (dst (* block 110))
            (scales (make-vector 12 0)) (group-scales (make-vector 16 0.0))
            (lanes (make-vector 256 0)) (max-scale 0.0) (amax 0.0))
        (dotimes (group 16)
          (let* ((solution (nl-llm-ggml--make-q3-quants-reference
                            floats (+ src (* group 16))))
                 (scale (aref solution 0))
                 (abs-scale (abs scale)))
            (when (> abs-scale amax)
              (setq amax abs-scale max-scale scale))
            (aset group-scales group scale)
            (dotimes (i 16)
              (aset lanes (+ (* group 16) i) (aref (aref solution 1) i)))))
        (let* ((iscale (if (/= max-scale 0.0)
                           (nl-llm-ggml--round-f32 (/ -32.0 max-scale)) 0.0))
               (d (if (/= iscale 0.0)
                      (nl-llm-ggml--round-f32 (/ 1.0 iscale)) 0.0))
               (dh (nl-llm-ggml--f32-bits-to-half
                    (nl-llm-ggml--float-to-f32-bits d)))
               (decoded-d (nl-llm-ggml--ieee-to-float dh 5 10 15)))
          (when (/= iscale 0.0)
            (dotimes (group 16)
              (let* ((l (max -32 (min 31
                                      (nl-llm-ggml--nearest-int-f32
                                       (nl-llm-ggml--round-f32
                                        (* iscale (aref group-scales group)))))))
                     (packed (+ l 32))
                     (slot (if (< group 8) group (- group 8))))
                (aset scales slot
                      (logior (aref scales slot)
                              (if (< group 8) (logand packed 15)
                                (ash (logand packed 15) 4))))
                (let ((hi-slot (+ 8 (% group 4))))
                  (aset scales hi-slot
                        (logior (aref scales hi-slot)
                                (ash (logand (ash packed -4) 3)
                                     (* 2 (/ group 4))))))))
          (dotimes (group 16)
            (let* ((packed (if (< group 8)
                               (logand (aref scales group) 15)
                             (ash (aref scales (- group 8)) -4)))
                   (hi (logand (ash (aref scales (+ 8 (% group 4)))
                                    (- (* 2 (/ group 4)))) 3))
                   (signed-scale (- (+ packed (* hi 16)) 32))
                   (gd (nl-llm-ggml--round-f32 (* decoded-d signed-scale))))
              (unless (= gd 0.0)
                (dotimes (i 16)
                  (let* ((v (aref floats (+ src (* group 16) i)))
                         (q (max -4 (min 3
                                         (nl-llm-ggml--nearest-int-f32
                                          (nl-llm-ggml--round-f32 (/ v gd)))))))
                    (aset lanes (+ (* group 16) i) (+ q 4))))))
          (dotimes (i 12) (aset result (+ dst 96 i) (aref scales i)))
          (aset result (+ dst 108) (logand dh 255))
          (aset result (+ dst 109) (ash dh -8)))
        (dotimes (j 256)
          (let* ((code (aref lanes j))
                 (chunk (/ j 128)) (plane (/ (% j 128) 32))
                 (lane (% j 32))
                 (high-index (+ dst lane))
                 (mask (ash 1 (+ (* chunk 4) plane))))
            (when (> code 3)
              (aset result high-index (logior (aref result high-index) mask))
              (setq code (- code 4)))
            (let* ((qindex (+ dst 32 (* chunk 32) lane))
                   (old (aref result qindex)))
              (aset result qindex
                    (logior old (ash (logand code 3) (* plane 2)))))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--make-qkx2-quants-k-reference
    (floats start weights n nmax rmin rdelta nstep)
  "Return a b13726 K-quant group scale, minimum, and codes."
  (let ((minimum (aref floats start)) (maximum (aref floats start))
        (sum-w (aref weights 0))
        (sum-x (nl-llm-ggml--round-f32 (* (aref weights 0) (aref floats start))))
        (codes (make-vector n 0)) (aux (make-vector n 0))
        (scale 0.0) (best-error 0.0))
    (dotimes (i n)
      (let ((x (aref floats (+ start i))))
        (when (< x minimum) (setq minimum x))
        (when (> x maximum) (setq maximum x))
        (when (> i 0)
          (setq sum-w (nl-llm-ggml--round-f32 (+ sum-w (aref weights i)))
                sum-x (nl-llm-ggml--round-f32
                       (+ sum-x (nl-llm-ggml--round-f32
                                 (* (aref weights i) x))))))))
    (when (> minimum 0.0) (setq minimum 0.0))
    (if (= maximum minimum)
        nil
      (let* ((range (nl-llm-ggml--round-f32 (- maximum minimum)))
             (iscale (nl-llm-ggml--round-f32 (/ nmax range))))
        (setq scale (nl-llm-ggml--round-f32 (/ 1.0 iscale)))
        (dotimes (i n)
          (let* ((x (aref floats (+ start i)))
                 (q (max 0 (min nmax (nl-llm-ggml--nearest-int-f32
                                      (nl-llm-ggml--round-f32
                                       (* iscale (nl-llm-ggml--round-f32
                                                  (- x minimum))))))))
                 (difference (nl-llm-ggml--round-f32
                              (- (nl-llm-ggml--round-f32
                                  (+ (nl-llm-ggml--round-f32 (* scale q)) minimum)) x)))
                 (error (nl-llm-ggml--round-f32 (* difference difference))))
            (aset codes i q)
            (setq best-error (nl-llm-ggml--round-f32
                              (+ best-error
                                 (nl-llm-ggml--round-f32
                                  (* (aref weights i) error)))))))
        (dotimes (step (1+ nstep))
          (let* ((step-scale (nl-llm-ggml--round-f32 (* rdelta step)))
                 (step-offset (nl-llm-ggml--round-f32 (+ rmin step-scale)))
                 (step-limit (nl-llm-ggml--round-f32 (+ step-offset nmax)))
                 (candidate-iscale (nl-llm-ggml--round-f32
                                    (/ step-limit
                                       (nl-llm-ggml--round-f32
                                        (- maximum minimum)))))
                 (sum-l 0.0) (sum-l2 0.0) (sum-xl 0.0))
            (dotimes (i n)
              (let* ((x (aref floats (+ start i)))
                     (q (max 0 (min nmax
                                    (nl-llm-ggml--nearest-int-f32
                                     (nl-llm-ggml--round-f32
                                      (* candidate-iscale
                                         (nl-llm-ggml--round-f32 (- x minimum))))))))
                     (w (aref weights i))
                     (wl (nl-llm-ggml--round-f32 (* w q)))
                     (wll (nl-llm-ggml--round-f32 (* wl q)))
                     (wlx (nl-llm-ggml--round-f32 (* wl x))))
                (aset aux i q)
                (setq sum-l (nl-llm-ggml--round-f32 (+ sum-l wl))
                      sum-l2 (nl-llm-ggml--round-f32 (+ sum-l2 wll))
                      sum-xl (nl-llm-ggml--round-f32 (+ sum-xl wlx))))
            (let* ((det (nl-llm-ggml--round-f32
                         (- (nl-llm-ggml--round-f32 (* sum-w sum-l2))
                            (nl-llm-ggml--round-f32 (* sum-l sum-l)))))
                   (new-scale 0.0) (new-min 0.0))
              (when (> det 0.0)
                (setq new-scale
                      (nl-llm-ggml--round-f32
                       (/ (nl-llm-ggml--round-f32
                           (- (nl-llm-ggml--round-f32 (* sum-w sum-xl))
                              (nl-llm-ggml--round-f32 (* sum-x sum-l)))) det))
                      new-min
                      (nl-llm-ggml--round-f32
                       (/ (nl-llm-ggml--round-f32
                           (- (nl-llm-ggml--round-f32 (* sum-l2 sum-x))
                              (nl-llm-ggml--round-f32 (* sum-l sum-xl)))) det)))
                (when (> new-min 0.0)
                  (setq new-min 0.0
                        new-scale (nl-llm-ggml--round-f32 (/ sum-xl sum-l2))))
                (let ((error-sum 0.0))
                  (dotimes (i n)
                    (let* ((x (aref floats (+ start i)))
                           (difference (nl-llm-ggml--round-f32
                                        (- (nl-llm-ggml--round-f32
                                            (+ (nl-llm-ggml--round-f32
                                                (* new-scale (aref aux i))) new-min)) x)))
                           (square (nl-llm-ggml--round-f32 (* difference difference)))
                           (weighted (nl-llm-ggml--round-f32 (* (aref weights i) square))))
                      (setq error-sum (nl-llm-ggml--round-f32 (+ error-sum weighted)))))
                  (when (< error-sum best-error)
                    (setq best-error error-sum scale new-scale minimum new-min)
                    (dotimes (i n) (aset codes i (aref aux i))))))))))))
        (vector scale (- minimum) codes)))

(defun nl-llm-ggml--encode-q4-k-reference (floats)
  "Encode FLOATS as Q4_K blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 256) 144) 0)))
    (unless (= (% count 256) 0)
      (error "Q4_K input length must be a multiple of 256"))
    (dotimes (block (/ count 256))
      (let ((src (* block 256)) (dst (* block 144))
            (scales (make-vector 12 0)) (group-scales (make-vector 8 0.0))
            (mins (make-vector 8 0.0)) (lanes (make-vector 256 0))
            (max-scale 0.0) (max-min 0.0))
        (dotimes (group 8)
          (let ((sum-x2 0.0) (weights (make-vector 32 0.0)))
            (dotimes (i 32)
              (let ((x (aref floats (+ src (* group 32) i))))
                (setq sum-x2
                      (nl-llm-ggml--round-f32
                       (+ sum-x2 (nl-llm-ggml--round-f32 (* x x)))))))
            (let ((average (nl-llm-ggml--round-f32 (sqrt (/ sum-x2 32.0)))))
              (dotimes (i 32)
                (aset weights i
                      (nl-llm-ggml--round-f32
                       (+ average (abs (aref floats (+ src (* group 32) i))))))))
            (let* ((solution (nl-llm-ggml--make-qkx2-quants-k-reference
                              floats (+ src (* group 32)) weights 32 15 -1.0 0.1 20))
                   (scale (aref solution 0)) (minimum (aref solution 1)))
              (aset group-scales group scale)
              (aset mins group minimum)
              (setq max-scale (max max-scale scale)
                    max-min (max max-min minimum))
              (dotimes (i 32)
                (aset lanes (+ (* group 32) i) (aref (aref solution 2) i)))))
        (let* ((inv-scale (if (> max-scale 0.0)
                              (nl-llm-ggml--round-f32 (/ 63.0 max-scale)) 0.0))
               (inv-min (if (> max-min 0.0)
                            (nl-llm-ggml--round-f32 (/ 63.0 max-min)) 0.0)))
          (dotimes (group 8)
            (let* ((scale-code (if (= inv-scale 0.0) 0
                                 (max 0 (min 63
                                             (nl-llm-ggml--nearest-int-f32
                                              (nl-llm-ggml--round-f32
                                               (* inv-scale
                                                  (aref group-scales group))))))))
                   (min-code (if (= inv-min 0.0) 0
                               (max 0 (min 63
                                           (nl-llm-ggml--nearest-int-f32
                                            (nl-llm-ggml--round-f32
                                             (* inv-min (aref mins group)))))))))
              (if (< group 4)
                  (progn
                    (aset scales group scale-code)
                    (aset scales (+ group 4) min-code))
                (aset scales (+ group 4)
                      (logior (logand scale-code 15) (ash (logand min-code 15) 4)))
                (aset scales (- group 4)
                      (logior (aref scales (- group 4))
                              (ash (ash scale-code -4) 6)))
                (aset scales group
                      (logior (aref scales group) (ash (ash min-code -4) 6))))))
          (let* ((d (if (= inv-scale 0.0) 0.0
                      (nl-llm-ggml--round-f32 (/ max-scale 63.0))))
                 (dm (if (= inv-min 0.0) 0.0
                       (nl-llm-ggml--round-f32 (/ max-min 63.0))))
                 (dh (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits d)))
                 (mh (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits dm)))
                 (decoded-d (nl-llm-ggml--ieee-to-float dh 5 10 15))
                 (decoded-m (nl-llm-ggml--ieee-to-float mh 5 10 15)))
            (dotimes (group 8)
              (let* ((sm (nl-llm-ggml--get-scale-min-k4 scales 0 group))
                     (gd (nl-llm-ggml--round-f32 (* decoded-d (aref sm 0))))
                     (gm (nl-llm-ggml--round-f32 (* decoded-m (aref sm 1)))))
                (unless (= gd 0.0)
                  (dotimes (i 32)
                    (let* ((v (aref floats (+ src (* group 32) i)))
                           (q (max 0 (min 15
                                          (nl-llm-ggml--nearest-int-f32
                                           (nl-llm-ggml--round-f32
                                            (/ (nl-llm-ggml--round-f32 (+ v gm))
                                               gd)))))))
                      (aset lanes (+ (* group 32) i) q)))))
            (dotimes (i 12) (aset result (+ dst 4 i) (aref scales i)))
            (aset result dst (logand dh 255))
            (aset result (1+ dst) (ash dh -8))
            (aset result (+ dst 2) (logand mh 255))
            (aset result (+ dst 3) (ash mh -8))
            (dotimes (chunk 4)
              (dotimes (i 32)
                (aset result (+ dst 16 (* chunk 32) i)
                      (logior (aref lanes (+ (* chunk 64) i))
                              (ash (aref lanes (+ (* chunk 64) i 32)) 4)))))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--encode-q5-k-reference (floats)
  "Encode FLOATS as Q5_K blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 256) 176) 0)))
    (unless (= (% count 256) 0)
      (error "Q5_K input length must be a multiple of 256"))
    (dotimes (block (/ count 256))
      (let ((src (* block 256)) (dst (* block 176))
            (scales (make-vector 12 0)) (group-scales (make-vector 8 0.0))
            (mins (make-vector 8 0.0)) (lanes (make-vector 256 0))
            (max-scale 0.0) (max-min 0.0))
        (dotimes (group 8)
          (let ((sum-x2 0.0) (weights (make-vector 32 0.0)))
            (dotimes (i 32)
              (let ((x (aref floats (+ src (* group 32) i))))
                (setq sum-x2
                      (nl-llm-ggml--round-f32
                       (+ sum-x2 (nl-llm-ggml--round-f32 (* x x)))))))
            (let ((average (nl-llm-ggml--round-f32 (sqrt (/ sum-x2 32.0)))))
              (dotimes (i 32)
                (aset weights i
                      (nl-llm-ggml--round-f32
                       (+ average (abs (aref floats (+ src (* group 32) i))))))))
            (let* ((solution (nl-llm-ggml--make-qkx2-quants-k-reference
                              floats (+ src (* group 32)) weights 32 31 -0.5 0.1 15))
                   (scale (aref solution 0)) (minimum (aref solution 1)))
              (aset group-scales group scale)
              (aset mins group minimum)
              (setq max-scale (max max-scale scale)
                    max-min (max max-min minimum))
              (dotimes (i 32)
                (aset lanes (+ (* group 32) i) (aref (aref solution 2) i))))))
        (let* ((inv-scale (if (> max-scale 0.0)
                              (nl-llm-ggml--round-f32 (/ 63.0 max-scale)) 0.0))
               (inv-min (if (> max-min 0.0)
                            (nl-llm-ggml--round-f32 (/ 63.0 max-min)) 0.0)))
          (dotimes (group 8)
            (let* ((scale-code (if (= inv-scale 0.0) 0
                                 (max 0 (min 63
                                             (nl-llm-ggml--nearest-int-f32
                                              (nl-llm-ggml--round-f32
                                               (* inv-scale
                                                  (aref group-scales group))))))))
                   (min-code (if (= inv-min 0.0) 0
                               (max 0 (min 63
                                           (nl-llm-ggml--nearest-int-f32
                                            (nl-llm-ggml--round-f32
                                             (* inv-min (aref mins group)))))))))
              (if (< group 4)
                  (progn
                    (aset scales group scale-code)
                    (aset scales (+ group 4) min-code))
                (aset scales (+ group 4)
                      (logior (logand scale-code 15) (ash (logand min-code 15) 4)))
                (aset scales (- group 4)
                      (logior (aref scales (- group 4))
                              (ash (ash scale-code -4) 6)))
                (aset scales group
                      (logior (aref scales group) (ash (ash min-code -4) 6))))))
          (let* ((d (if (= inv-scale 0.0) 0.0
                      (nl-llm-ggml--round-f32 (/ max-scale 63.0))))
                 (dm (if (= inv-min 0.0) 0.0
                       (nl-llm-ggml--round-f32 (/ max-min 63.0))))
                 (dh (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits d)))
                 (mh (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits dm)))
                 (decoded-d (nl-llm-ggml--ieee-to-float dh 5 10 15))
                 (decoded-m (nl-llm-ggml--ieee-to-float mh 5 10 15)))
            (dotimes (group 8)
              (let* ((sm (nl-llm-ggml--get-scale-min-k4 scales 0 group))
                     (gd (nl-llm-ggml--round-f32 (* decoded-d (aref sm 0))))
                     (gm (nl-llm-ggml--round-f32 (* decoded-m (aref sm 1)))))
                (unless (= gd 0.0)
                  (dotimes (i 32)
                    (let* ((v (aref floats (+ src (* group 32) i)))
                           (q (max 0 (min 31
                                          (nl-llm-ggml--nearest-int-f32
                                           (nl-llm-ggml--round-f32
                                            (/ (nl-llm-ggml--round-f32 (+ v gm))
                                               gd)))))))
                      (aset lanes (+ (* group 32) i) q))))))
            (dotimes (i 12) (aset result (+ dst 4 i) (aref scales i)))
            (aset result dst (logand dh 255))
            (aset result (1+ dst) (ash dh -8))
            (aset result (+ dst 2) (logand mh 255))
            (aset result (+ dst 3) (ash mh -8))
            (dotimes (chunk 4)
              (dotimes (i 32)
                (let* ((l1 (aref lanes (+ (* chunk 64) i)))
                       (l2 (aref lanes (+ (* chunk 64) i 32)))
                       (high-index (+ dst 16 i))
                       (low1 (if (> l1 15) (- l1 16) l1))
                       (low2 (if (> l2 15) (- l2 16) l2)))
                  (when (> l1 15)
                    (aset result high-index
                          (logior (aref result high-index) (ash 1 (* 2 chunk)))))
                  (when (> l2 15)
                    (aset result high-index
                          (logior (aref result high-index) (ash 2 (* 2 chunk)))))
                  (aset result (+ dst 48 (* chunk 32) i)
                        (logior low1 (ash low2 4))))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml--make-qx-quants-q6-reference (floats start)
  "Return b13726 Q6_K group scale and unsigned centered codes."
  (let ((maximum 0.0) (amax 0.0) (lanes (make-vector 16 0)))
    (dotimes (i 16)
      (let ((x (aref floats (+ start i))))
        (when (> (abs x) amax)
          (setq amax (abs x) maximum x))))
    (if (< amax 1e-15)
        (vector 0.0 lanes)
      (let ((iscale (nl-llm-ggml--round-f32 (/ -32.0 maximum)))
            (sum-lx 0.0) (sum-l2 0.0) (scale 0.0))
        (dotimes (i 16)
          (let* ((x (aref floats (+ start i)))
                 (l (max -32 (min 31
                                 (nl-llm-ggml--nearest-int-f32
                                  (nl-llm-ggml--round-f32 (* iscale x))))))
                 (w (nl-llm-ggml--round-f32 (* x x)))
                 (wlx (nl-llm-ggml--round-f32 (* (nl-llm-ggml--round-f32 (* w x)) l)))
                 (wl2 (nl-llm-ggml--round-f32 (* (nl-llm-ggml--round-f32 (* w l)) l))))
            (aset lanes i (+ l 32))
            (setq sum-lx (nl-llm-ggml--round-f32 (+ sum-lx wlx))
                  sum-l2 (nl-llm-ggml--round-f32 (+ sum-l2 wl2)))))
        (setq scale (if (= sum-l2 0.0) 0.0
                      (nl-llm-ggml--round-f32 (/ sum-lx sum-l2))))
        (let ((best (nl-llm-ggml--round-f32 (* scale sum-lx))))
          (dotimes (pass 19)
            (let ((step (- pass 9)))
              (unless (= step 0)
                (setq iscale
                      (nl-llm-ggml--round-f32
                       (/ (- (+ 32.0 (* 0.1 step))) maximum))
                      sum-lx 0.0 sum-l2 0.0)
                (let ((trial (make-vector 16 32)))
                  (dotimes (i 16)
                    (let* ((x (aref floats (+ start i)))
                           (l (max -32 (min 31
                                           (nl-llm-ggml--nearest-int-f32
                                            (nl-llm-ggml--round-f32 (* iscale x))))))
                           (w (nl-llm-ggml--round-f32 (* x x)))
                           (wlx (nl-llm-ggml--round-f32
                                 (* (nl-llm-ggml--round-f32 (* w x)) l)))
                           (wl2 (nl-llm-ggml--round-f32
                                 (* (nl-llm-ggml--round-f32 (* w l)) l))))
                      (aset trial i (+ l 32))
                      (setq sum-lx (nl-llm-ggml--round-f32 (+ sum-lx wlx))
                            sum-l2 (nl-llm-ggml--round-f32 (+ sum-l2 wl2)))))
                  (when (and (> sum-l2 0.0)
                             (> (nl-llm-ggml--round-f32 (* sum-lx sum-lx))
                                (nl-llm-ggml--round-f32 (* best sum-l2))))
                    (setq scale (nl-llm-ggml--round-f32 (/ sum-lx sum-l2))
                          best (nl-llm-ggml--round-f32 (* scale sum-lx))
                          lanes trial))))))
        (vector scale lanes))))))

(defun nl-llm-ggml--encode-q6-k-reference (floats)
  "Encode FLOATS as Q6_K blocks following llama.cpp b13726."
  (let* ((count (length floats))
         (result (make-string (* (/ count 256) 210) 0)))
    (unless (= (% count 256) 0)
      (error "Q6_K input length must be a multiple of 256"))
    (dotimes (block (/ count 256))
      (let ((src (* block 256)) (dst (* block 210))
            (scales (make-vector 16 0)) (group-scales (make-vector 16 0.0))
            (lanes (make-vector 256 0)) (max-scale 0.0) (max-abs-scale 0.0))
        (dotimes (group 16)
          (let* ((solution (nl-llm-ggml--make-qx-quants-q6-reference
                            floats (+ src (* group 16))))
                 (scale (aref solution 0)) (absolute (abs scale)))
            (aset group-scales group scale)
            (when (> absolute max-abs-scale)
              (setq max-abs-scale absolute max-scale scale))
            (dotimes (i 16)
              (aset lanes (+ (* group 16) i) (aref (aref solution 1) i)))))
        (if (< max-abs-scale 1e-15)
            nil
          (let* ((iscale (nl-llm-ggml--round-f32 (/ -128.0 max-scale)))
                 (d (nl-llm-ggml--round-f32 (/ 1.0 iscale)))
                 (dh (nl-llm-ggml--f32-bits-to-half
                      (nl-llm-ggml--float-to-f32-bits d)))
                 (decoded-d (nl-llm-ggml--ieee-to-float dh 5 10 15)))
            (aset result (+ dst 208) (logand dh 255))
            (aset result (+ dst 209) (ash dh -8))
            (dotimes (group 16)
              (let ((scale (max -128 (min 127
                                          (nl-llm-ggml--nearest-int-f32
                                           (nl-llm-ggml--round-f32
                                            (* iscale (aref group-scales group))))))))
                (aset scales group (logand scale 255))))
            (dotimes (group 16)
              (let ((d-group (nl-llm-ggml--round-f32
                              (* decoded-d
                                 (let ((v (aref scales group)))
                                   (if (>= v 128) (- v 256) v))))))
                (unless (= d-group 0.0)
                  (dotimes (i 16)
                    (let* ((x (aref floats (+ src (* group 16) i)))
                           (q (max -32 (min 31
                                           (nl-llm-ggml--nearest-int-f32
                                            (nl-llm-ggml--round-f32 (/ x d-group)))))))
                      (aset lanes (+ (* group 16) i) (+ q 32))))))
            (dotimes (i 16) (aset result (+ dst 192 i) (aref scales i)))
            (dotimes (chunk 2)
              (dotimes (j 32)
                (let* ((base (+ (* chunk 128) j))
                       (q1 (aref lanes base)) (q2 (aref lanes (+ base 32)))
                       (q3 (aref lanes (+ base 64))) (q4 (aref lanes (+ base 96)))
                       (ql0 (logior (logand q1 15) (ash (logand q3 15) 4)))
                       (ql1 (logior (logand q2 15) (ash (logand q4 15) 4)))
                       (qh (logior (ash q1 -4) (ash (ash q2 -4) 2)
                                   (ash (ash q3 -4) 4) (ash (ash q4 -4) 6))))
                  (aset result (+ dst (* chunk 64) j) ql0)
                  (aset result (+ dst (* chunk 64) 32 j) ql1)
                  (aset result (+ dst 128 (* chunk 32) j) qh)))))))))
    (encode-coding-string result 'binary)))

(defun nl-llm-ggml-to-int8-rows (type string rows cols)
  "Decode STRING as TYPE and pack ROWS of COLS as per-row scaled int8.
Return a plist with :payload, :scales, :words-per-row, :rows, and :cols.
The payload uses four signed int8 lanes per little-endian u32, padding each
row with zero lanes to a multiple of four; :scales is little-endian f32."
  (unless (and (integerp rows) (> rows 0) (integerp cols) (> cols 0))
    (error "Rows and columns must be positive integers"))
  (let* ((count (* rows cols))
         (values (nl-llm-ggml-decode type string count))
         (words-per-row (/ (+ cols 3) 4))
         (stride (* words-per-row 4))
         (payload (make-string (* rows stride) 0))
         (scales (make-string (* rows 4) 0)))
    (dotimes (row rows)
      (let ((maximum 0.0))
        (dotimes (col cols)
          (let ((value (aref values (+ (* row cols) col))))
            (unless (and (= value value) (< (abs value) 3.4e38))
              (error "Non-finite weight at row %d column %d" row col))
            (setq maximum (max maximum (abs value)))))
        (let* ((scale-bits
                (nl-llm-ggml--float-to-f32-bits
                 (if (= maximum 0.0) 1.0 (/ maximum 127.0))))
               (scale (nl-llm-ggml--ieee-to-float scale-bits 8 23 127)))
          (nl-llm-ggml--write-u32le scales (* row 4) scale-bits)
          (dotimes (col cols)
            (let* ((value (aref values (+ (* row cols) col)))
                   (quotient (nl-llm-ggml--ieee-to-float
                              (nl-llm-ggml--float-to-f32-bits (/ value scale))
                              8 23 127))
                   (quantized (max -127 (min 127 (round quotient)))))
              (aset payload (+ (* row stride) col) (logand quantized 255)))))))
    (list :payload (encode-coding-string payload 'binary)
          :scales (encode-coding-string scales 'binary)
          :words-per-row words-per-row :rows rows :cols cols)))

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
