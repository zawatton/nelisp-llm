;;; nl-llm-convert-nanbeige.el --- Nanbeige conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--nanbeige-int (value)
  "Convert VALUE with Python `int' rules used by NanbeigeModel."
  (cond ((integerp value) value)
        ((floatp value) (truncate value))
        ((eq value t) 1)
        ((eq value :false) 0)
        ((stringp value)
         (let ((digits (nl-llm-convert--python-int-text value)))
           (if digits
               (string-to-number digits)
             (signal 'error
                     (list (concat "ValueError: invalid literal for int() with base 10: "
                                   (nl-llm-convert--python-repr value)))))))
        ((hash-table-p value)
         (signal 'error
                 (list "TypeError: int() argument must be a string, a bytes-like object or a real number, not 'dict'")))
        ((consp value)
         (signal 'error
                 (list "TypeError: int() argument must be a string, a bytes-like object or a real number, not 'list'")))
        (t (signal 'error
                   (list (concat "TypeError: int() argument must be a string, a bytes-like object or a real number, not '"
                                 (cond ((or (null value) (eq value :null)) "NoneType")
                                       (t (format "%s" value))) "'"))))))

(defun nl-llm-convert-nanbeige-gguf-operations (parent-operations hparams)
  "Append NanbeigeModel.set_gguf_parameters operations after its parent."
  (let* ((raw-loops (gethash "num_loops" hparams 1))
         (n-loops (nl-llm-convert--nanbeige-int
                   (if (nl-llm-convert--python-truthy-p raw-loops)
                       raw-loops 1)))
         (skip (if (nl-llm-convert--python-truthy-p
                    (gethash "skip_loop_final_norm" hparams :false))
                   t :false)))
    (when (< n-loops 1) (setq n-loops 1))
    (append parent-operations
            (list (list 'add_num_loops n-loops)
                  (list 'add_skip_loop_final_norm skip)))))

(provide 'nl-llm-convert-nanbeige)

;;; nl-llm-convert-nanbeige.el ends here
