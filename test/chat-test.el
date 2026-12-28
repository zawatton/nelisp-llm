;;; chat-test.el --- Jinja and chat tests -*- lexical-binding: t; -*-

(setq load-prefer-newer t)

(load (expand-file-name "../lisp/nl-llm-jinja.el"
                        (file-name-directory (or load-file-name buffer-file-name
                                                 default-directory))) nil t)
(require 'nl-llm-chat)

(defvar nl-llm-chat-test-failures 0)

(defun nl-llm-chat-test-check (name result)
  (princ (format "%-52s %s\n" name (if result "PASS" "FAIL")))
  (unless result
    (setq nl-llm-chat-test-failures (1+ nl-llm-chat-test-failures))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory
                (or load-file-name buffer-file-name default-directory)))))
       (template (with-temp-buffer
                   (insert-file-contents (expand-file-name "test/chat-literal.jinja" root))
                   (buffer-string)))
       (expected (with-temp-buffer
                   (insert-file-contents
                    (expand-file-name "test/fixtures/chat-literal.expected" root))
                   (buffer-string))))
  (nl-llm-chat-test-check
   "literal template matches llama.cpp b13726"
   (equal (nl-llm-jinja-render (nl-llm-jinja-compile template) nil) expected))
  (nl-llm-chat-test-check
   "empty template renders empty string"
   (equal (nl-llm-jinja-render (nl-llm-jinja-compile "") nil) ""))
  (nl-llm-chat-test-check
   "non-string template is rejected"
   (condition-case nil (progn (nl-llm-jinja-compile nil) nil) (error t))))

(let ((root (file-name-directory
             (directory-file-name
              (file-name-directory (or load-file-name buffer-file-name
                                       default-directory))))))
  (dolist (case '("name" "missing" "path" "index" "upper" "length"
                  "if" "for" "tojson" "arithmetic" "compare" "concat"
                  "boolean"))
    (let* ((template-file (expand-file-name (concat "test/chat-" case ".jinja") root))
           (expected-file (expand-file-name
                           (concat "test/fixtures/chat-" case ".expected") root))
           (template (with-temp-buffer
                       (insert-file-contents template-file)
                       (buffer-string)))
           (vars (cond ((equal case "name") '(("name" . "Ada")))
                       ((equal case "path")
                        '(("user" . (("name" . "Ada")))))
                       ((equal case "index")
                        '(("items" . ["first" "second"])))
                       ((equal case "upper") '(("value" . "hello")))
                       ((equal case "length") '(("values" . [1 2 3])))
                       ((equal case "if") '(("enabled" . t)))
                       ((equal case "compare") '(("role" . "user")))
                       ((equal case "boolean")
                        '(("enabled" . t) ("count" . 2)))
                       ((equal case "tojson")
                        '(("data" . (("a" . 1) ("b" . "ok")))))
                       ((equal case "for") '(("items" . ["a" "b" "c"])))))
           (expected (with-temp-buffer
                       (insert-file-contents expected-file)
                       (buffer-string))))
      (nl-llm-chat-test-check
       (format "%s variable follows llama.cpp b13726" case)
       (equal (nl-llm-jinja-render (nl-llm-jinja-compile template) vars)
              expected)))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (expected (with-temp-buffer
                   (insert-file-contents
                    (expand-file-name "test/fixtures/chat-api.expected" root))
                   (buffer-string))))
  (nl-llm-chat-test-check
   "chat API renders OpenAI plist messages against reference"
   (equal
    (nl-llm-chat-apply
     '((:role "user" :content "Hi")
       (("role" . "assistant") ("content" . "Hello")))
     '(:template "{% for message in messages %}{{ message.role }}:{{ message.content }}
{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
       :add-generation-prompt t))
    expected)))

(let ((rendered
       (nl-llm-chat-apply nil
                          '(:template "{{ bos_token }}{{ label }}{{ eos_token }}"
                            :bos "[B]" :eos "[E]"
                            :kwargs (:label "ok")))))
  (nl-llm-chat-test-check "chat API exposes kwargs and token overrides"
                          (equal rendered "[B]ok[E]")))

(when (> nl-llm-chat-test-failures 0)
  (kill-emacs 1))

;;; chat-test.el ends here
