;;; server.el --- Start the nl-llm HTTP server -*- lexical-binding: t; -*-

;;; Code:
(add-to-list 'load-path (expand-file-name "../lisp" (file-name-directory load-file-name)))
(require 'nl-llm-server)
(nl-llm-server-start (or (and (getenv "LLM_PORT") (string-to-number (getenv "LLM_PORT"))) 8080))
(message "nl-llm server listening on 127.0.0.1:%d" (process-contact nl-llm-server-process :service))
;;; server.el ends here
