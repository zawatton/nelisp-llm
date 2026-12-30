;;; openai-concurrency-test.el --- OpenAI client worker checks -*- lexical-binding: t; -*-

(load (expand-file-name "../tools/llm.el"
                        (file-name-directory (or load-file-name buffer-file-name))) nil t)

(let ((active 0) (maximum 0) (calls 0) result)
  (setq result
        (nl-llm-openai-benchmark
         "https://example.test/v1" "worker-test" '("first" "second" "third" "fourth")
         nil '(:threads 4 :retries 0 :retry-delay 0)
         (lambda (_url _headers body _timeout)
           (let* ((json-object-type 'alist)
                  (json-array-type 'vector)
                  (data (json-read-from-string body))
                  (messages (cdr (assq 'messages data)))
                  (prompt (cdr (assq 'content (aref messages 0)))))
             (setq active (1+ active) calls (1+ calls)
                   maximum (max maximum active))
             (when (and (fboundp 'make-thread) (fboundp 'thread-join))
               (sleep-for 0.02))
             (setq active (1- active))
             `((choices . [((message . ((content . ,prompt)))
                            (finish_reason . "stop"))])
               (usage . ((completion_tokens . 1))))))))
  (let ((rows (plist-get result :requests)))
    (unless (and (= calls 4)
                 (equal (mapcar (lambda (row) (plist-get row :prompt)) rows)
                        '("first" "second" "third" "fourth"))
                 (equal (mapcar (lambda (row) (plist-get row :text)) rows)
                        '("first" "second" "third" "fourth"))
                 (if (and (fboundp 'make-thread) (fboundp 'thread-join))
                     (> maximum 1)
                   (= maximum 1)))
      (error "OpenAI worker results/order/concurrency check failed: max=%d calls=%d"
             maximum calls))))

(let ((error-seen nil))
  (condition-case nil
      (nl-llm-openai-benchmark "https://example.test" "m" '("p") nil
                               '(:threads 0) (lambda (&rest _) nil))
    (user-error (setq error-seen t)))
  (unless error-seen (error "OpenAI client accepted a nonpositive thread count")))

(princ "OpenAI worker pool checks passed\n")

;;; openai-concurrency-test.el ends here
