;;; convert-gemma4-mmproj-modify-test.el --- Gemma4 tensor transform parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_MMPROJ_MODIFY_CASES")
                 "/tmp/convert-gemma4-mmproj-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-gemma4-vision-audio-modify-step
                        (gethash "name" case) (gethash "data" case))
                     (error (list :error
                                  (replace-regexp-in-string
                                   "[‘’]" "'" (error-message-string err))))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (outputs (mapcar (lambda (item)
                              (cons (car item) (cadr item)))
                            (gethash "outputs" expected))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma4 mmproj modify case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car-safe actual) :outputs) (equal (cadr actual) outputs))
          (error "Gemma4 mmproj modify case %s expected %S, got %S"
                 (gethash "label" case) outputs actual)))
      (let* ((embedding-expected (gethash "embedding_expected" case))
             (embedding-error (gethash "error" embedding-expected))
             (embedding-name
              (replace-regexp-in-string "\\`model\\." "" (gethash "name" case)))
             (embedding-actual
              (condition-case err
                  (nl-llm-convert-embedding-gemma2-vision-audio-modify-step
                   embedding-name (gethash "data" case))
                (error (list :error
                             (replace-regexp-in-string
                              "[‘’]" "'" (error-message-string err))))))
             (embedding-outputs
              (mapcar (lambda (item) (cons (car item) (cadr item)))
                      (gethash "outputs" embedding-expected))))
        (if embedding-error
            (unless (equal embedding-actual (list :error embedding-error))
              (error "EmbeddingGemma2 vision/audio case %s expected error %S, got %S"
                     (gethash "label" case) embedding-error embedding-actual))
          (unless (and (eq (car-safe embedding-actual) :outputs)
                       (equal (cadr embedding-actual) embedding-outputs))
            (error "EmbeddingGemma2 vision/audio case %s expected %S, got %S"
                   (gethash "label" case) embedding-outputs embedding-actual)))))
    (setq count (1+ count)))
  (princ (format "Gemma4 and EmbeddingGemma2 mmproj modification parity: %d cases passed\n" count)))

;;; convert-gemma4-mmproj-modify-test.el ends here
