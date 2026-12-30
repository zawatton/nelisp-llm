;;; bench-chat-speed.el --- Measure compiled chat rendering -*- lexical-binding: t; -*-

(require 'cl-lib)
(require 'nl-llm-jinja)

(let* ((messages
        (vconcat
         (mapcar (lambda (index)
                   (list (cons "role" "user")
                         (cons "content" (format "message-%d" index))))
                 (number-sequence 1 50))))
       (vars (list (cons "messages" messages)))
       (compiled
        (nl-llm-jinja-compile
         "{% for message in messages %}{{ message.role }}:{{ message.content }};{% endfor %}"))
       (timing (benchmark-run 100 (nl-llm-jinja-render compiled vars))))
  (princ (format "50-message compiled render: %.3f ms average over 100 calls (%d GC runs)\n"
                 (* 1000 (/ (car timing) 100.0))
                 (cadr timing))))

;;; bench-chat-speed.el ends here
