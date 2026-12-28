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

(defun nl-llm-ggml-decode (type string n)
  "Decode N scalar values of TYPE from little-endian STRING.
Implemented scalar types are f32, f16, and bf16."
  (let* ((name (nl-llm-ggml--type-name type))
         (width (cond ((member name '("f32")) 4)
                      ((member name '("f16" "bf16")) 2)
                      (t (error "Decoder not implemented for GGML type %s" name))))
         (required (* n width)))
    (unless (and (integerp n) (>= n 0) (= (length string) required))
      (error "Expected %d bytes for %d values of %s, got %d"
             required n name (length string)))
    (let ((result (make-vector n 0.0)) (offset 0) (i 0))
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
