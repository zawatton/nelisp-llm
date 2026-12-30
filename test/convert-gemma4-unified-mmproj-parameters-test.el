;;; convert-gemma4-unified-mmproj-parameters-test.el --- Gemma4 Unified projector parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_UNIFIED_MMPROJ_PARAMETERS_CASES")
                 "/tmp/convert-gemma4-unified-mmproj-parameters-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (expected '((add_clip_vision_projector_type "gemma4uv")
                   (add_clip_audio_projector_type "gemma4ua")))
       (actual (nl-llm-convert-gemma4-unified-mmproj-gguf-operations)))
  (unless (equal actual expected)
    (error "Gemma4 Unified projector override expected %S, got %S" expected actual))
  (unless (= (length cases) 1)
    (error "Gemma4 Unified projector reference fixture count mismatch"))
  (let* ((case (car cases))
         (calls (mapcar (lambda (call) (cons (intern (car call)) (cdr call)))
                        (gethash "expected" case))))
    (unless (equal actual calls)
      (error "Gemma4 Unified projector source expected %S, got %S" calls actual)))
  (princ "Gemma4 Unified mmproj parameter parity: 1 case passed\n"))

;;; convert-gemma4-unified-mmproj-parameters-test.el ends here
