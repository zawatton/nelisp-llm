;;; quant-test.el --- GGML scalar quantization tests -*- lexical-binding: t; -*-

(require 'ert)
(require 'nl-llm-quantize)

(defconst nl-llm-quant-test--directory
  (file-name-directory (or load-file-name buffer-file-name default-directory)))

(defun nl-llm-quant-test--fixture (name suffix)
  "Read quant fixture NAME with SUFFIX."
  (with-temp-buffer
    (set-buffer-multibyte nil)
    (insert-file-contents-literally
     (expand-file-name (format "fixtures/quant/%s.%s" name suffix)
                       nl-llm-quant-test--directory))
    (buffer-string)))

(ert-deftest nl-llm-ggml-type-descriptors ()
  (should (equal (nl-llm-ggml-type 'f16) '(:name "f16" :block 1 :bytes 2)))
  (should (equal (nl-llm-ggml-type "q4_K") '(:name "q4_K" :block 256 :bytes 144)))
  (should (equal (nl-llm-ggml-type 30) '(:name "bf16" :block 1 :bytes 2))))

(ert-deftest nl-llm-ggml-type-descriptors-reference-table ()
  (let ((lines (split-string (nl-llm-quant-test--fixture "types" "tsv") "\n" t)))
    (dolist (line lines)
      (let* ((fields (split-string line "\t"))
             (actual (nl-llm-ggml-type (string-to-number (nth 0 fields)))))
        (should (equal (plist-get actual :name) (nth 1 fields)))
        (should (= (plist-get actual :block) (string-to-number (nth 2 fields))))
        (should (= (plist-get actual :bytes) (string-to-number (nth 3 fields))))))))

(ert-deftest nl-llm-ggml-decode-f16-reference ()
  (let ((input (nl-llm-quant-test--fixture "f16" "input"))
        (expected (nl-llm-quant-test--fixture "f16" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'f16 input 4) expected))))

(ert-deftest nl-llm-ggml-decode-bf16-reference ()
  (let ((input (nl-llm-quant-test--fixture "bf16" "input"))
        (expected (nl-llm-quant-test--fixture "bf16" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'bf16 input 4) expected))))

(ert-deftest nl-llm-ggml-decode-q4-0-reference ()
  (let ((input (nl-llm-quant-test--fixture "q4_0" "input"))
        (expected (nl-llm-quant-test--fixture "q4_0" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q4_0 input 32) expected))))

(ert-deftest nl-llm-ggml-decode-q4-1-reference ()
  (let ((input (nl-llm-quant-test--fixture "q4_1" "input"))
        (expected (nl-llm-quant-test--fixture "q4_1" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q4_1 input 32) expected))))

(ert-deftest nl-llm-ggml-decode-q5-0-reference ()
  (let ((input (nl-llm-quant-test--fixture "q5_0" "input"))
        (expected (nl-llm-quant-test--fixture "q5_0" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q5_0 input 32) expected))))

(ert-deftest nl-llm-ggml-decode-q5-1-reference ()
  (let ((input (nl-llm-quant-test--fixture "q5_1" "input"))
        (expected (nl-llm-quant-test--fixture "q5_1" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q5_1 input 32) expected))))

(ert-deftest nl-llm-ggml-decode-q8-0-reference ()
  (let ((input (nl-llm-quant-test--fixture "q8_0" "input"))
        (expected (nl-llm-quant-test--fixture "q8_0" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q8_0 input 32) expected))))

(ert-deftest nl-llm-ggml-decode-q1-0-reference ()
  (let ((input (nl-llm-quant-test--fixture "q1_0" "input"))
        (expected (nl-llm-quant-test--fixture "q1_0" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q1_0 input 128) expected))))

(ert-deftest nl-llm-ggml-decode-q2-0-reference ()
  (let ((input (nl-llm-quant-test--fixture "q2_0" "input"))
        (expected (nl-llm-quant-test--fixture "q2_0" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q2_0 input 64) expected))))

(ert-deftest nl-llm-ggml-decode-mxfp4-reference ()
  (let ((input (nl-llm-quant-test--fixture "mxfp4" "input"))
        (expected (nl-llm-quant-test--fixture "mxfp4" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'mxfp4 input 32) expected))))

(ert-deftest nl-llm-ggml-decode-nvfp4-reference ()
  (let ((input (nl-llm-quant-test--fixture "nvfp4" "input"))
        (expected (nl-llm-quant-test--fixture "nvfp4" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'nvfp4 input 64) expected))))

(ert-deftest nl-llm-ggml-decode-f8-e4m3-reference ()
  (let ((input (nl-llm-quant-test--fixture "f8_e4m3" "input"))
        (expected (nl-llm-quant-test--fixture "f8_e4m3" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'f8_e4m3 input 7) expected))))

(ert-deftest nl-llm-ggml-decode-tq1-0-reference ()
  (let ((input (nl-llm-quant-test--fixture "tq1_0" "input"))
        (expected (nl-llm-quant-test--fixture "tq1_0" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'tq1_0 input 256) expected))))

(ert-deftest nl-llm-ggml-decode-tq2-0-reference ()
  (let ((input (nl-llm-quant-test--fixture "tq2_0" "input"))
        (expected (nl-llm-quant-test--fixture "tq2_0" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'tq2_0 input 256) expected))))

(ert-deftest nl-llm-ggml-decode-ptq1-0-reference ()
  (let ((input (nl-llm-quant-test--fixture "ptq1_0" "input"))
        (expected (nl-llm-quant-test--fixture "ptq1_0" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'ptq1_0 input 128) expected))))

(ert-deftest nl-llm-ggml-decode-iq2-xxs-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq2_xxs" "input"))
        (expected (nl-llm-quant-test--fixture "iq2_xxs" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq2_xxs input 256) expected))))

(ert-deftest nl-llm-ggml-decode-iq1-m-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq1_m" "input"))
        (expected (nl-llm-quant-test--fixture "iq1_m" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq1_m input 256) expected))))

(ert-deftest nl-llm-ggml-decode-iq2-s-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq2_s" "input"))
        (expected (nl-llm-quant-test--fixture "iq2_s" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq2_s input 256) expected))))

(ert-deftest nl-llm-ggml-decode-iq3-s-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq3_s" "input"))
        (expected (nl-llm-quant-test--fixture "iq3_s" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq3_s input 256) expected))))

(ert-deftest nl-llm-ggml-decode-iq3-xxs-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq3_xxs" "input"))
        (expected (nl-llm-quant-test--fixture "iq3_xxs" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq3_xxs input 256) expected))))

(ert-deftest nl-llm-ggml-decode-iq2-xs-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq2_xs" "input"))
        (expected (nl-llm-quant-test--fixture "iq2_xs" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq2_xs input 256) expected))))

(ert-deftest nl-llm-ggml-decode-iq1-s-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq1_s" "input"))
        (expected (nl-llm-quant-test--fixture "iq1_s" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq1_s input 256) expected))))

(ert-deftest nl-llm-ggml-decode-iq4-nl-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq4_nl" "input"))
        (expected (nl-llm-quant-test--fixture "iq4_nl" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq4_nl input 32) expected))))

(ert-deftest nl-llm-ggml-decode-q2-k-reference ()
  (let ((input (nl-llm-quant-test--fixture "q2_K" "input"))
        (expected (nl-llm-quant-test--fixture "q2_K" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q2_K input 256) expected))))

(ert-deftest nl-llm-ggml-decode-q3-k-reference ()
  (let ((input (nl-llm-quant-test--fixture "q3_K" "input"))
        (expected (nl-llm-quant-test--fixture "q3_K" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q3_K input 256) expected))))

(ert-deftest nl-llm-ggml-decode-iq4-xs-reference ()
  (let ((input (nl-llm-quant-test--fixture "iq4_xs" "input"))
        (expected (nl-llm-quant-test--fixture "iq4_xs" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'iq4_xs input 256) expected))))

(ert-deftest nl-llm-ggml-decode-q6-k-reference ()
  (let ((input (nl-llm-quant-test--fixture "q6_K" "input"))
        (expected (nl-llm-quant-test--fixture "q6_K" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q6_K input 256) expected))))

(ert-deftest nl-llm-ggml-decode-q8-k-reference ()
  (let ((input (nl-llm-quant-test--fixture "q8_K" "input"))
        (expected (nl-llm-quant-test--fixture "q8_K" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q8_K input 256) expected))))

(ert-deftest nl-llm-ggml-decode-q8-1-reference-layout ()
  (let ((input (nl-llm-quant-test--fixture "q8_1" "input"))
        (expected (nl-llm-quant-test--fixture "q8_1" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q8_1 input 32) expected))))

(ert-deftest nl-llm-ggml-decode-q4-k-reference ()
  (let ((input (nl-llm-quant-test--fixture "q4_K" "input"))
        (expected (nl-llm-quant-test--fixture "q4_K" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q4_K input 256) expected))))

(ert-deftest nl-llm-ggml-decode-q5-k-reference ()
  (let ((input (nl-llm-quant-test--fixture "q5_K" "input"))
        (expected (nl-llm-quant-test--fixture "q5_K" "f32")))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'q5_K input 256) expected))))

(ert-deftest nl-llm-ggml-decode-f32-identity ()
  (let ((bytes (unibyte-string 0 0 128 63 0 0 0 192)))
    (should (equal (nl-llm-ggml-decode 'f32 bytes 2) [1.0 -2.0]))
    (should (equal (nl-llm-ggml-decode-to-f32-string 'f32 bytes 2) bytes))))

(ert-deftest nl-llm-ggml-decode-scalar-storage-types ()
  "Check scalar storage layouts without a GGML to_float callback."
  (should (= (aref (nl-llm-ggml-decode 'i8 (unibyte-string #xff) 1) 0) -1.0))
  (should (= (aref (nl-llm-ggml-decode 'i16 (unibyte-string #xfe #xff) 1) 0) -2.0))
  (should (= (aref (nl-llm-ggml-decode 'i32
                                       (unibyte-string #xfd #xff #xff #xff) 1) 0)
             -3.0))
  (should (= (aref (nl-llm-ggml-decode 'i64
                                       (unibyte-string #xfc #xff #xff #xff
                                                       #xff #xff #xff #xff) 1) 0)
             -4.0))
  (should (= (aref (nl-llm-ggml-decode 'f64
                                       (unibyte-string 0 0 0 0 0 0 #xf4 #x3f) 1) 0)
             1.25)))

(ert-run-tests-batch-and-exit)

(provide 'quant-test)

;;; quant-test.el ends here
