;;; nl-llm-convert-base.el --- HF conversion base helpers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)

(defun nl-llm-convert--nested-architecture (config)
  "Return architecture selection from CONFIG, or nil when it is absent.

Raise the same empty-array condition as indexing the reference Python list."
  (let* ((missing (make-symbol "missing"))
         (architectures (gethash "architectures" config missing)))
    (when (and (not (eq architectures missing)) (not (eq architectures :null)))
      (cond ((consp architectures) (cons t (car architectures)))
            ((null architectures) (error "list index out of range"))
            ((and (vectorp architectures) (> (length architectures) 0))
             (cons t (aref architectures 0)))
            ((vectorp architectures) (error "list index out of range"))
            ((stringp architectures) (cons t (aref architectures 0)))
            (t (error "'architectures' object is not subscriptable"))))))

(defun nl-llm-convert-find-hparam (hparams keys &optional optional)
  "Return the first key in KEYS present in HPARAMS.

When OPTIONAL is non-nil, return nil if none are present.  Otherwise signal
the b13726 `find_hparam' missing-key message."
  (let* ((missing (make-symbol "missing")) (all-keys keys) (value missing))
    (while (and keys (eq value missing))
      (setq value (gethash (car keys) hparams missing)
            keys (cdr keys)))
    (if (eq value missing)
        (if optional nil
          (let* ((message (concat "could not find any of: ["
                                  (mapconcat
                                   (lambda (key) (format "'%s'" key))
                                   all-keys ", ") "]"))
                 (quote-char (if (and (string-match-p "'" message)
                                      (not (string-match-p "\\\"" message)))
                                 "\"" "'")))
            (error "%s%s%s" quote-char message quote-char)))
      value)))

(defun nl-llm-convert-model-part-names (directory prefix suffix)
  "Return sorted entries in DIRECTORY matching PREFIX and SUFFIX.

This follows b13726 `ModelBase.get_model_part_names'; matching directories
are included because that method only examines names."
  (sort (cl-remove-if-not
         (lambda (name)
           (and (not (member name '("." "..")))
                (string-prefix-p prefix name)
                (string-suffix-p suffix name)))
         (directory-files directory nil))
        #'string<))

(defun nl-llm-convert-get-model-architecture (hparams model-type)
  "Return the b13726 model architecture in HPARAMS for MODEL-TYPE.

HPARAMS is a hash table decoded from config.json.  MODEL-TYPE is the symbol
`text' or `mmproj'.  This follows `get_model_architecture' in
`src/conversion/base.py'."
  (let* ((text-config (gethash "text_config" hparams
                               (make-hash-table :test 'equal)))
         (vision-config (gethash "vision_config" hparams
                                 (make-hash-table :test 'equal)))
         (architectures (gethash "architectures" hparams))
         (ssm-config (gethash "ssm_cfg" hparams))
         (arch (cond ((and (listp architectures) architectures)
                      (car architectures))
                     ((and (vectorp architectures) (> (length architectures) 0))
                      (aref architectures 0))
                     ((hash-table-p ssm-config)
                      (concat (gethash "layer" ssm-config "Mamba")
                              "ForCausalLM"))))
         (special-text-architectures
          '("NEOChatModel" "StepVLForConditionalGeneration"
            "Sarashina2VisionForCausalLM"
            "Exaone4_5_ForConditionalGeneration"
            "Step3p7ForConditionalGeneration" "KimiK3ForConditionalGeneration"
            "KimiK31ForConditionalGeneration"
            "Nemotron3_5TranscribeForConditionalGeneration"
            "HiggsAudio3Model")))
    (if (and (eq model-type 'text)
             (member arch special-text-architectures))
        arch
      (let ((selected
             (cond ((eq model-type 'text)
                    (nl-llm-convert--nested-architecture text-config))
                   ((eq model-type 'mmproj)
                    (nl-llm-convert--nested-architecture vision-config)))))
        (when selected (setq arch (cdr selected)))
        (when (or (null arch) (eq arch :null))
          (let ((selected (nl-llm-convert--nested-architecture text-config)))
            (when selected (setq arch (cdr selected)))))
        (if (or (null arch) (eq arch :null))
            (let ((model-type-value (gethash "model_type" hparams)))
              (if (or (null model-type-value) (eq model-type-value :null))
                  (error "Failed to detect model architecture")
                model-type-value))
          arch)))))

(provide 'nl-llm-convert-base)

;;; nl-llm-convert-base.el ends here
