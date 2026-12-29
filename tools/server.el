;;; server.el --- Start the nl-llm HTTP server -*- lexical-binding: t; -*-

;;; Code:
(add-to-list 'load-path (expand-file-name "../lisp" (file-name-directory load-file-name)))
(require 'nl-llm-server)
(let* ((parallel-text (getenv "LLM_PARALLEL"))
       (parallel (if parallel-text (max 1 (string-to-number parallel-text)) 1))
       (backend (nl-llm-server-test-backend nil nil t))
       (info-hook (plist-get backend :model-info)))
  (setq nl-llm-server-backend
        (plist-put backend :model-info
                   (lambda ()
                     (let ((info (funcall info-hook)))
                       (plist-put info :n-slots parallel))))))
(let* ((port-text (getenv "LLM_PORT"))
       (host-text (getenv "LLM_HOST"))
       (socket-path (getenv "LLM_SOCKET_PATH"))
       (timeout-text (getenv "LLM_CONNECTION_TIMEOUT"))
       (cors-origin (getenv "LLM_CORS_ORIGIN"))
       (cors-origins (getenv "LLM_CORS_ORIGINS"))
       (cors-methods (getenv "LLM_CORS_METHODS"))
       (cors-headers (getenv "LLM_CORS_HEADERS"))
       (tools-enabled (getenv "LLM_TOOLS_ENABLED"))
       (cors-credentials (getenv "LLM_CORS_CREDENTIALS"))
       (metrics-text (getenv "LLM_METRICS")))
  (setq nl-llm-server-api-key (getenv "LLM_API_KEY")
        nl-llm-server-host (or host-text "127.0.0.1")
        nl-llm-server-path-prefix (or (getenv "LLM_PATH_PREFIX") "")
        nl-llm-server-static-directory (getenv "LLM_STATIC_DIRECTORY")
        nl-llm-server-slot-save-directory (getenv "LLM_SLOT_SAVE_DIRECTORY"))
  (when metrics-text
    (setq nl-llm-server-metrics-enabled
          (member (downcase metrics-text) '("1" "true" "yes" "on"))))
  (when cors-origin
    (setq nl-llm-server-cors (not (string-empty-p cors-origin))
          nl-llm-server-cors-origins cors-origin))
  (when cors-origins
    (setq nl-llm-server-cors-origins cors-origins))
  (when (and tools-enabled (not cors-origin) (not cors-origins))
    (setq nl-llm-server-cors-origins "localhost"))
  (when cors-methods
    (setq nl-llm-server-cors-methods cors-methods))
  (when cors-headers
    (setq nl-llm-server-cors-headers cors-headers))
  (when cors-credentials
    (setq nl-llm-server-cors-credentials
          (not (member (downcase cors-credentials) '("0" "false" "no" "off")))))
  (when timeout-text
    (setq nl-llm-server-connection-timeout (string-to-number timeout-text)))
  (nl-llm-server-start (if port-text (string-to-number port-text) 8080)
                       nil socket-path)
  (message "nl-llm server listening on %s"
           (or socket-path
               (format "127.0.0.1:%d"
                       (process-contact nl-llm-server-process :service)))))
;;; server.el ends here
