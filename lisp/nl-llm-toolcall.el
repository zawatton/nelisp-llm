;;; nl-llm-toolcall.el --- Tool and reasoning stream parsing -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
;; This module provides the common textual chat formats used by the PEG chat
;; parser and the automatic parser.  It has no run-time process dependencies.

;;; Code:

(require 'cl-lib)
(require 'json)
(require 'subr-x)
(require 'nl-llm-peg)

(cl-defstruct (nl-llm-toolcall-parser (:constructor nl-llm-toolcall--make-parser))
  template format tools)

(defvar nl-llm-toolcall--id-counter 0
  "Dynamically bound counter used to generate missing call IDs.")

(defun nl-llm-toolcall-parser (template-text plist)
  "Build a tool-call parser for TEMPLATE-TEXT and configuration PLIST.
PLIST may provide :tools and :format.  Format is inferred from the template
when omitted.  The returned parser is immutable and safe to reuse."
  (unless (stringp template-text) (signal 'wrong-type-argument (list 'stringp template-text)))
  (let ((format (or (plist-get plist :format)
                    (cond ((string-match-p "<\\(?:tool_call\\|function=\\)" template-text) 'tagged)
                           ((string-match-p "<|assistant to=" template-text) 'harmony)
                           ((string-match-p "function_call" template-text) 'python)
                           ((string-match-p "function\\|tool_calls" template-text) 'json)
                           (t 'generic)))))
    (nl-llm-toolcall--make-parser :template template-text :format format
                                  :tools (plist-get plist :tools))))

(defun nl-llm-toolcall--json-read (text)
  "Read JSON TEXT into plist/list values, repairing a streamed prefix first."
  (let ((json-object-type 'plist) (json-array-type 'list)
        (json-key-type 'keyword) (json-false :false) (json-null nil))
    (condition-case nil
        (json-parse-string text :object-type 'plist :array-type 'list
                           :null-object nil :false-object :false)
      (error
       (let ((fixed (nl-llm-toolcall--repair-json text)))
         (condition-case nil
             (json-parse-string fixed :object-type 'plist :array-type 'list
                                :null-object nil :false-object :false)
           (error text)))))))

(defun nl-llm-toolcall--repair-json (text)
  "Close open JSON strings and containers in TEXT, without changing its prefix."
  (let ((i 0) (quoted nil) (escaped nil) (stack nil))
    (while (< i (length text))
      (let ((ch (aref text i)))
        (cond (escaped (setq escaped nil))
              ((and quoted (= ch ?\\)) (setq escaped t))
              ((= ch ?\") (setq quoted (not quoted)))
              ((not quoted)
               (cond ((memq ch '(?{ ?\[)) (push (if (= ch ?{) ?} ?\]) stack))
                     ((memq ch '(?} ?\])) (when stack (pop stack)))))))
      (setq i (1+ i)))
    (concat text (if quoted "\"" "") (apply #'string stack))))

(defun nl-llm-toolcall--find-end (text start open close)
  "Return position after CLOSE paired with OPEN in TEXT starting at START.
Respect JSON quotes when OPEN/CLOSE are braces.  Nil means incomplete."
  (let ((depth 0) (quoted nil) (escaped nil) (i start) answer)
    (while (and (< i (length text)) (null answer))
      (let ((ch (aref text i)))
        (cond (escaped (setq escaped nil))
              ((and quoted (= ch ?\\)) (setq escaped t))
              ((= ch ?\") (setq quoted (not quoted)))
              ((not quoted)
               (cond ((= ch open) (setq depth (1+ depth)))
                     ((= ch close) (setq depth (1- depth))
                      (when (= depth 0) (setq answer (1+ i))))))))
      (setq i (1+ i)))
    answer))

(defun nl-llm-toolcall--call (id name args)
  (list :id (or id (format "call_%d" (setq nl-llm-toolcall--id-counter
                                               (1+ nl-llm-toolcall--id-counter))))
        :name name :arguments args))

(defun nl-llm-toolcall--json-call (object)
  "Return a normalized tool-call plist for JSON OBJECT, or nil."
  (when (listp object)
    (let* ((fn (or (plist-get object :function) object))
           (name (or (plist-get fn :name) (plist-get object :name)))
           (args (or (plist-get fn :arguments) (plist-get fn :parameters)
                     (plist-get object :arguments) (plist-get object :parameters)))
           (id (plist-get object :id)))
      (when (stringp name) (nl-llm-toolcall--call id name args)))))

(defun nl-llm-toolcall--scan-json (text)
  "Scan TEXT for top-level JSON function calls, returning calls and spans."
  (let ((i 0) calls spans)
    (while (and (< i (length text)) (string-match "[{\\[]" text i))
      (let* ((start (match-beginning 0))
             (end (nl-llm-toolcall--find-end text start
                                             (aref text start)
                                             (if (= (aref text start) ?{) ?} ?\]))))
        (if (null end) (setq i (length text))
          (let* ((raw (substring text start end))
                 (value (nl-llm-toolcall--json-read raw))
                 (candidate (if (and (listp value) (plist-get value :tool_calls))
                                (plist-get value :tool_calls) (list value))))
            (dolist (obj candidate)
              (let ((call (nl-llm-toolcall--json-call obj)))
                (when call (push call calls) (push (cons start end) spans))))
            (setq i end)))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-tagged (text &optional partial)
  "Scan common XML and function marker formats in TEXT."
  (let ((i 0) calls spans)
    (while (string-match "<\\(?:tool_call\\|function=\\([^>]+\\)\\)>?" text i)
      (let* ((start (match-beginning 0)) (head-end (match-end 0))
             (tagged-name (match-string 1 text))
             (close-match (string-match "</tool_call>\\|</function>" text head-end))
             (close (or close-match (length text)))
             (close-end (if close-match (match-end 0) close))
             (body (string-trim (substring text head-end close)))
             (name tagged-name) (args nil))
        (unless name
          (when (string-match "\\`\\([^[:space:]{]+\\)\\(?:[[:space:]]+\\|[[:space:]]*\\)" body)
            (setq name (match-string 1 body) body (substring body (match-end 0)))))
        (when (and close-match (stringp name) (not (string-empty-p name)))
          (setq args (if (string-empty-p body) nil (nl-llm-toolcall--json-read body)))
          (push (nl-llm-toolcall--call nil name args) calls)
          (push (cons start close-end) spans))
        (setq i (max head-end (if (and partial (null close-match)) (length text) close-end)))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-harmony (text &optional partial)
  "Scan Harmony-style `to=NAME' assistant headers in TEXT."
  (let ((i 0) calls spans)
    (while (string-match "<|assistant[^|]*[ \t]to=\\([[:alnum:]_.-]+\\)[^|]*|>" text i)
      (let* ((start (match-beginning 0)) (header-end (match-end 0))
             (name (match-string 1 text))
             (end-match (string-match "<|\\(?:call\\|im_end\\|fim_suffix\\)|>" text header-end))
             (body-end (or end-match (length text)))
             (span-end (if end-match (match-end 0) body-end))
             (body (string-trim (substring text header-end body-end))))
        (when (or end-match (not partial))
          (push (nl-llm-toolcall--call nil name (if (string-empty-p body) nil
                                                  (nl-llm-toolcall--json-read body))) calls)
          (push (cons start span-end) spans))
        (setq i (max header-end span-end))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--python-arguments (text)
  "Parse comma-separated Python keyword arguments in TEXT into a plist."
  (let ((i 0) (length (length text)) (start 0) (quoted nil) (escaped nil)
        (depth 0) pieces result)
    (while (< i length)
      (let ((ch (aref text i)))
        (cond
         (escaped (setq escaped nil))
         ((and quoted (= ch ?\\)) (setq escaped t))
         ((memq ch '(?\" ?')) (if (eq quoted ch) (setq quoted nil)
                                   (unless quoted (setq quoted ch))))
         ((not quoted)
          (cond ((memq ch '(?{ ?\[ ?\()) (setq depth (1+ depth)))
                ((memq ch '(?} ?\] ?\))) (setq depth (max 0 (1- depth))))
                ((and (= ch ?,) (= depth 0))
                 (push (substring text start i) pieces)
                 (setq start (1+ i)))))))
      (setq i (1+ i)))
    (push (substring text start) pieces)
    (dolist (piece (nreverse pieces))
      (setq piece (string-trim piece))
      (when (string-match "\\`\\([[:alpha:]_][[:alnum:]_]*\\)[ \t]*=[ \t]*\\(.*\\)\\'" piece)
        (let* ((key (intern (concat ":" (match-string 1 piece))))
               (raw (match-string 2 piece))
               (value (cond ((equal raw "True") t) ((equal raw "False") :false)
                            ((equal raw "None") nil)
                            ((and (> (length raw) 1) (= (aref raw 0) ?'))
                             (substring raw 1 (1- (length raw))))
                            (t (condition-case nil (json-parse-string raw)
                                 (error raw))))))
          (setq result (append result (list key value))))))
    result))

(defun nl-llm-toolcall--scan-python (text &optional partial)
  "Scan Python-style `name(key=value)' calls in TEXT."
  (ignore partial)
  (let ((i 0) calls spans)
    (while (string-match "\\b\\([[:alpha:]_][[:alnum:]_]*\\)[ \t]*(" text i)
      (let* ((start (match-beginning 0)) (name (match-string 1 text))
             (open (1- (match-end 0)))
             (end (nl-llm-toolcall--find-end text open ?\( ?\))))
        (if (null end) (setq i (length text))
          (push (nl-llm-toolcall--call nil name
                                       (nl-llm-toolcall--python-arguments
                                        (substring text (1+ open) (1- end)))) calls)
          (push (cons start end) spans)
          (setq i end))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--pending-start (text format)
  "Return the earliest open tool marker or incomplete trigger in TEXT."
  (let ((start nil)
        (open-regex (pcase format
                      ('tagged "<\\(?:tool_call>\\|function=[^>]*>\\)")
                      ('harmony "<|assistant[^|]*to=[^|]*|>")
                      ('json "[\\[{]")
                      (_ "<\\(?:tool_call>\\|function=[^>]*>\\)\\|<|assistant[^|]*to=[^|]*|>\\|[\\[{]")))
        (i 0))
    (while (string-match open-regex text i)
      (let* ((at (match-beginning 0)) (end (match-end 0))
             (close (cond ((string-prefix-p "<tool_call>" (match-string 0 text))
                           (string-match "</tool_call>" text end))
                          ((string-prefix-p "<function=" (match-string 0 text))
                           (string-match "</function>" text end))
                          ((string-prefix-p "<|assistant" (match-string 0 text))
                           (string-match "<|\\(?:call\\|im_end\\|fim_suffix\\)|>" text end))
                          (t (nl-llm-toolcall--find-end text at (aref text at)
                                                       (if (= (aref text at) ?{) ?} ?\]))))))
        (unless close (setq start (if start (min start at) at)))
        (setq i (max (1+ at) end))))
    (let ((triggers (pcase format
                      ('tagged '("<tool_call>" "<function="))
                      ('harmony '("<|assistant to="))
                      (_ '("<tool_call>" "<function=" "<|assistant to=")))))
      (dolist (trigger triggers)
        (let ((limit (min (length trigger) (length text))) (n 1) found)
          (while (and (<= n limit) (null found))
            (when (string= (substring text (- (length text) n)) (substring trigger 0 n))
              (setq found (- (length text) n)))
            (setq n (1+ n)))
          (when found (setq start (if start (min start found) found)))))
    start)))

(defun nl-llm-toolcall--remove-spans (text spans)
  "Remove ordered SPANS from TEXT, preserving all other characters."
  (let ((cursor 0) (parts nil))
    (dolist (span spans)
      (when (>= (car span) cursor)
        (push (substring text cursor (car span)) parts)
        (setq cursor (cdr span))))
    (push (substring text cursor) parts)
    (apply #'concat (nreverse parts))))

(defun nl-llm-toolcall--reasoning (text)
  "Return (CONTENT REASONING) after extracting common reasoning markers."
  (let ((content "") (reasoning "") (cursor 0) (inside nil))
    (while (string-match "</?\\(?:think\\|analysis\\)>" text cursor)
      (let ((start (match-beginning 0)) (end (match-end 0))
            (marker (match-string 0 text)))
        (if inside (setq reasoning (concat reasoning (substring text cursor start)))
          (setq content (concat content (substring text cursor start))))
        (setq inside (not (string-match-p "\\`</" marker)) cursor end)))
    (if inside (setq reasoning (concat reasoning (substring text cursor)))
      (setq content (concat content (substring text cursor))))
    (list content reasoning)))

(defun nl-llm-toolcall-parse (parser text partial)
  "Parse TEXT using PARSER, returning :content, :reasoning and :tool-calls.
PARTIAL is non-nil while the assistant output may continue.  Incomplete tool
markers remain in content until their call can be parsed."
  (unless (nl-llm-toolcall-parser-p parser)
    (signal 'wrong-type-argument (list 'nl-llm-toolcall-parser-p parser)))
  (let* ((nl-llm-toolcall--id-counter 0)
         (format (nl-llm-toolcall-parser-format parser))
         (scanned (cond ((eq format 'tagged) (nl-llm-toolcall--scan-tagged text partial))
                        ((eq format 'harmony) (nl-llm-toolcall--scan-harmony text partial))
                        ((eq format 'python) (nl-llm-toolcall--scan-python text partial))
                        (t (let ((json (nl-llm-toolcall--scan-json text))
                                 (tagged (nl-llm-toolcall--scan-tagged text partial)))
                             (list (append (car json) (car tagged))
                                   (sort (append (cadr json) (cadr tagged))
                                         (lambda (a b) (< (car a) (car b)))))))))
         (calls (car scanned)) (raw-spans (cadr scanned))
         (pending (and partial (nl-llm-toolcall--pending-start text format)))
         (spans (if pending (append raw-spans (list (cons pending (length text)))) raw-spans))
         (without-tools (nl-llm-toolcall--remove-spans text spans))
         (reason (nl-llm-toolcall--reasoning without-tools)))
    (ignore partial)
    (list :content (car reason) :reasoning (cadr reason) :tool-calls calls)))

(defun nl-llm-toolcall-trigger-words (parser)
  "Return trigger strings for PARSER's inferred chat format."
  (pcase (nl-llm-toolcall-parser-format parser)
    ('harmony '("<|assistant to=" "<|call|>"))
    ('tagged '("<tool_call>" "<function="))
    ('python '("("))
    ('json '("{\"name\"" "{\"tool_calls\""))
    (_ nil)))

(defun nl-llm-toolcall-grammar (parser)
  "Return the grammar text that prompts a call for PARSER."
  (pcase (nl-llm-toolcall-parser-format parser)
    ('harmony "<|assistant to=TOOL|>{JSON arguments}<|call|>")
    ('tagged "<tool_call>TOOL {JSON arguments}</tool_call>")
    ('python "TOOL(name=\"value\", count=1)")
    ('json "{\"name\":\"TOOL\",\"arguments\":{...}}")
    (_ "")))

(defun nl-llm-toolcall--delta-string (old new)
  (if (and (<= (length old) (length new))
           (string= old (substring new 0 (length old))))
      (substring new (length old))
    new))

(defun nl-llm-toolcall-delta (previous current)
  "Return an OpenAI-style append-only delta from PREVIOUS to CURRENT parse.
Content and reasoning fields contain only their new suffixes.  Each call delta
uses :index, :id, :name, and a JSON text suffix in :arguments."
  (let ((old-calls (plist-get previous :tool-calls)) (new-calls (plist-get current :tool-calls))
        (index 0) deltas)
    (dolist (call new-calls)
      (let* ((old (nth index old-calls))
             (name (plist-get call :name)) (old-name (and old (plist-get old :name)))
             (args (if (stringp (plist-get call :arguments)) (plist-get call :arguments)
                     (json-serialize (or (plist-get call :arguments) (make-hash-table)))))
             (old-args (if (and old (stringp (plist-get old :arguments)))
                           (plist-get old :arguments)
                         (if old (json-serialize (or (plist-get old :arguments) (make-hash-table))) ""))))
        (push (list :index index :id (and (null old) (plist-get call :id))
                    :name (and (not (equal name old-name)) name)
                    :arguments (nl-llm-toolcall--delta-string old-args args)) deltas))
      (setq index (1+ index)))
    (list :content (nl-llm-toolcall--delta-string (or (plist-get previous :content) "")
                                                   (or (plist-get current :content) ""))
          :reasoning (nl-llm-toolcall--delta-string (or (plist-get previous :reasoning) "")
                                                     (or (plist-get current :reasoning) ""))
          :tool-calls (nreverse deltas))))

(provide 'nl-llm-toolcall)
;;; nl-llm-toolcall.el ends here
