;;; server-test.el --- HTTP and backend smoke tests -*- lexical-binding: t; -*-

(require 'ert)
(require 'nl-llm-server)

(ert-deftest nl-llm-server-http-content-length ()
  (let ((request (nl-llm-http-parse "POST /health HTTP/1.1\r\nContent-Length: 2\r\n\r\nok")))
    (should (equal (nth 0 request) "POST"))
    (should (equal (nth 4 request) "ok"))))

(ert-deftest nl-llm-server-http-chunked ()
  (let ((request (nl-llm-http-parse "POST /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n\r\n")))
    (should (equal (nth 4 request) "ok"))))

(ert-deftest nl-llm-server-backend-completion ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (route (nl-llm-server--route "POST" "/v1/chat/completions" '(:messages nil) nil)))
    (should (= (car route) 200))
    (should (equal (plist-get (aref (plist-get (cadr route) :choices) 0) :finish_reason) "stop"))))

(ert-run-tests-batch-and-exit)
