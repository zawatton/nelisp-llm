;;; nl-llm-convert-gpt2.el --- GPT-2 conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--gpt2-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-gpt2-gguf-operations (hparams block-count file-type)
  "Return GPT2Model.set_gguf_parameters calls from b13726."
  (let* ((context (nl-llm-convert--gpt2-required hparams "n_ctx"))
         (embedding (nl-llm-convert--gpt2-required hparams "n_embd"))
         (feed-forward (* 4 embedding))
         (heads (nl-llm-convert--gpt2-required hparams "n_head"))
         (epsilon (nl-llm-convert--gpt2-required hparams "layer_norm_epsilon")))
    (list (list 'add_block_count block-count)
          (list 'add_context_length context)
          (list 'add_embedding_length embedding)
          (list 'add_feed_forward_length feed-forward)
          (list 'add_head_count heads)
          (list 'add_layer_norm_eps epsilon)
          (list 'add_file_type file-type))))

(defun nl-llm-convert--gpt2-transpose-first-two (data)
  "Return DATA with its first two axes transposed, as PyTorch does."
  (let* ((shape (nl-llm-convert--nested-shape data))
         (rank (length shape)))
    (when (< rank 2)
      (error "IndexError: Dimension out of range (expected to be in range of [-%d, %d], but got 1)"
             rank (1- rank))))
  (unless (and (listp data) data (listp (car data))
               (cl-every (lambda (row) (and (listp row)
                                            (= (length row) (length (car data)))))
                         data))
    (error "ValueError: expected a tensor with rectangular dimensions"))
  (let ((columns (length (car data))))
    (cl-loop for column below columns
             collect (mapcar (lambda (row) (nth column row)) data))))

(defun nl-llm-convert-gpt2-modify-step (name data &optional tensor-map)
  "Apply GPT2Model.modify_tensors to NAME and DATA from b13726.
Return `(:outputs PAIRS)'; a nil tensor map keeps the parent name mapping
identity for method-level tests."
  (if (or (string-suffix-p ".attn.bias" name)
          (string-suffix-p ".attn.masked_bias" name))
      (list :outputs nil)
    (let* ((transpose (or (string-suffix-p ".c_attn.weight" name)
                          (string-suffix-p ".c_proj.weight" name)
                          (string-suffix-p ".c_fc.weight" name)))
           (data (if transpose (nl-llm-convert--gpt2-transpose-first-two data)
                   data))
           (mapped (if tensor-map
                       (nl-llm-convert-map-tensor-name tensor-map name)
                     name)))
      (list :outputs (list (cons mapped data))))))

(defun nl-llm-convert-rugpt3xl-modify-sequence (events block-count)
  "Execute RuGPT3XLModel.modify_tensors and prepare_tensors on EVENTS.
Each event is a plist with :name, :data and :bid, and result pairs preserve
the b13726 generator's output order."
  (let ((parts (make-vector block-count nil))
        (orders (make-vector block-count nil))
        (outputs nil))
    (dolist (event events)
      (let* ((name (plist-get event :name))
             (data (plist-get event :data))
             (bid (plist-get event :bid)))
        (if (or (string-match-p "\\.self_attn\\.q_proj\\." name)
                (string-match-p "\\.self_attn\\.k_proj\\." name)
                (string-match-p "\\.self_attn\\.v_proj\\." name))
            (progn
              (unless bid (error "AssertionError: "))
              (unless (integerp bid)
                (error "TypeError: list indices must be integers or slices, not %s"
                       (cond ((stringp bid) "str") ((floatp bid) "float")
                             (t "NoneType"))))
              (let ((slot (if (< bid 0) (+ block-count bid) bid)))
              (unless (and (<= 0 slot) (< slot block-count))
                (error "IndexError: list index out of range"))
              (let* ((suffix (if (string-suffix-p ".weight" name) "weight" "bias"))
                     (part (cond ((string-match-p "\\.q_proj\\." name) "q")
                                 ((string-match-p "\\.k_proj\\." name) "k")
                                 (t "v")))
                     (key (concat part "." suffix))
                     (table (or (aref parts slot)
                                (let ((new (make-hash-table :test 'equal)))
                                  (aset parts slot new)
                                  new))))
                (unless (member key (aref orders slot))
                  (aset orders slot (append (aref orders slot) (list key))))
                (puthash key data table)
                (let ((q-key (concat "q." suffix))
                      (k-key (concat "k." suffix))
                      (v-key (concat "v." suffix)))
                  (when (and (gethash q-key table)
                             (gethash k-key table)
                             (gethash v-key table))
                    (let* ((fused (append (gethash q-key table)
                                          (gethash k-key table)
                                          (gethash v-key table)))
                           (fused-name
                            (nl-llm-convert-format-model-tensor-name
                             "GPT2" "ATTN_QKV" bid (concat "." suffix))))
                      (dolist (key (list q-key k-key v-key))
                        (remhash key table))
                      (aset orders slot
                            (cl-remove-if (lambda (key)
                                            (member key (list q-key k-key v-key)))
                                          (aref orders slot)))
                      (push (cons fused-name fused) outputs)))))))
          (push (cons name data) outputs))))
    (let ((pending nil))
      (dotimes (bid block-count)
        (dolist (key (aref orders bid))
          (push (format "(%d)%s" bid key) pending)))
      (when pending
        (error "ValueError: Unprocessed Q/K/V parts: %s"
               (concat "["
                       (mapconcat #'nl-llm-convert--python-repr
                                  (nreverse pending) ", ")
                       "]"))))
    (list :outputs (nreverse outputs))))

(provide 'nl-llm-convert-gpt2)

;;; nl-llm-convert-gpt2.el ends here
