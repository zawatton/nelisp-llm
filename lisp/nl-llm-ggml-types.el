;;; nl-llm-ggml-types.el --- GGML type descriptors -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Code:

(require 'cl-lib)

(defconst nl-llm-ggml--type-table
  '((f32 1 4) (f16 1 2) (q1_0 128 18) (q2_0 64 18)
    (q4_0 32 18) (q4_1 32 20) (q5_0 32 22) (q5_1 32 24)
    (q8_0 32 34) (q8_1 32 36) (q2_K 256 84) (q3_K 256 110)
    (q4_K 256 144) (q5_K 256 176) (q6_K 256 210)
    (iq2_xxs 256 66) (iq2_xs 256 74) (iq3_xxs 256 98)
    (iq1_s 256 50) (iq4_nl 32 18) (iq3_s 256 110) (iq2_s 256 82)
    (iq4_xs 256 136) (q8_K 256 292) (i8 1 1) (i16 1 2) (i32 1 4) (i64 1 8)
    (f64 1 8) (iq1_m 256 56) (bf16 1 2) (tq1_0 256 54)
    (tq2_0 256 66) (mxfp4 32 17) (nvfp4 64 36)
    (f8_e4m3 1 1) (ptq1_0 128 28))
  "GGML type name, elements per block, and encoded bytes per block.
Values follow llama.cpp b13726's `ggml_type_traits` table.")

(defconst nl-llm-ggml--enum-names
  '((0 . f32) (1 . f16) (2 . q4_0) (3 . q4_1) (6 . q5_0) (7 . q5_1)
    (8 . q8_0) (9 . q8_1) (10 . q2_K) (11 . q3_K) (12 . q4_K)
    (13 . q5_K) (14 . q6_K) (15 . q8_K) (16 . iq2_xxs) (17 . iq2_xs)
    (18 . iq3_xxs) (19 . iq1_s) (20 . iq4_nl) (21 . iq3_s) (22 . iq2_s)
    (23 . iq4_xs) (24 . i8) (25 . i16) (26 . i32) (27 . i64) (28 . f64)
    (29 . iq1_m) (30 . bf16) (34 . tq1_0) (35 . tq2_0) (39 . mxfp4)
    (40 . nvfp4) (41 . q1_0) (42 . q2_0) (43 . f8_e4m3) (143 . ptq1_0))
  "GGML enum values from llama.cpp b13726.")

(defun nl-llm-ggml-type (type)
  "Return a plist describing GGML TYPE, a symbol, string, or enum number.
The plist contains :name, :block, and :bytes."
  (let* ((name (cond ((symbolp type)
                     (or (and (assq type nl-llm-ggml--type-table) type)
                         (caar (cl-member (downcase (symbol-name type))
                                          nl-llm-ggml--type-table
                                          :key (lambda (entry)
                                                 (downcase (symbol-name (car entry))))
                                          :test #'string=))))
                     ((stringp type)
                      (caar (cl-member (downcase type) nl-llm-ggml--type-table
                                       :key (lambda (entry)
                                              (downcase (symbol-name (car entry))))
                                       :test #'string=)))
                     ((integerp type)
                      (cdr (assq type nl-llm-ggml--enum-names)))))
         (entry (and name (assq name nl-llm-ggml--type-table))))
    (unless entry (error "Unknown GGML type: %S" type))
  (list :name (symbol-name (car entry))
        :block (nth 1 entry)
        :bytes (nth 2 entry))))

(provide 'nl-llm-ggml-types)

;;; nl-llm-ggml-types.el ends here
