;;; convert-gemma4-vision-force-test.el --- Gemma4 vision quant parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_VISION_FORCE_CASES")
                 "/tmp/convert-gemma4-vision-force-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (actual (list :is-audio (if (nl-llm-convert-gemma4-vision-audio-is-audio-tensor name)
                                       t :false)
                         :force-quant
                         (nl-llm-convert-gemma4-vision-audio-force-quant name "PARENT")))
           (expected (gethash "expected" case))
           (want (list :is-audio (if (nl-llm-convert--python-truthy-p
                                      (gethash "is_audio" expected)) t :false)
                       :force-quant (gethash "force_quant" expected))))
      (unless (equal actual want)
        (error "Gemma4 vision/audio quant case %s expected %S, got %S"
               (gethash "label" case) want actual)))
    (setq count (1+ count)))
  (princ (format "Gemma4 vision/audio force-quant parity: %d cases passed\n" count)))

;;; convert-gemma4-vision-force-test.el ends here
