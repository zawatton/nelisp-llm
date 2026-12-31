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
  template format tools tool-choice parallel-tool-calls reasoning-format thinking-enabled
  tool-names tool-name-set tool-name-vector tool-schema-set
  continue-final-message continuation-content continuation-reasoning)

(defun nl-llm-toolcall--declared-name (tool)
  "Return TOOL's declared name from a normalized OpenAI-style tool value."
  (let ((function (if (listp tool) (plist-get tool :function) nil)))
    (or (and (listp function) (plist-get function :name))
        (and (listp tool) (plist-get tool :name)))))

(defun nl-llm-toolcall-parser (template-text plist)
  "Build a tool-call parser for TEMPLATE-TEXT and configuration PLIST.
PLIST may provide :tools and :format.  Format is inferred from the template
when omitted.  The returned parser is immutable and safe to reuse."
  (unless (stringp template-text) (signal 'wrong-type-argument (list 'stringp template-text)))
  (let* ((tools (plist-get plist :tools))
         (tool-names (delq nil (mapcar #'nl-llm-toolcall--declared-name tools)))
         (tool-name-set
          (when tool-names
            (let ((set (make-hash-table :test #'equal)))
              (dolist (name tool-names set) (puthash name t set)))))
         (format (or (plist-get plist :format)
                    (cond ((and (string-match-p "<atem:function_calls>" template-text)
                                (string-match-p "<|eom|>" template-text)) 'muse)
                          ((and (string-match-p "<|START_TEXT|>" template-text)
                                (string-match-p "<|START_ACTION|>" template-text)) 'cohere2moe)
                          ((string-match-p "<|START_ACTION|>" template-text) 'command7)
                          ((and (string-match-p ">>>all" template-text)
                                (string-match-p (regexp-quote ">>>${recipient}") template-text))
                           'functionary-v3-2)
                          ((and (string-match-p "<|channel_start|>" template-text)
                                (string-match-p "<toolcalls>" template-text)) 'olala)
                          ((and (string-match-p "<|constrain|>xml" template-text)
                                (string-match-p "rfl:parameter" template-text)) 'harmony-xml)
                          ((and (string-match-p (regexp-quote "]<]minimax[>[" ) template-text)
                                (string-match-p "<invoke name=" template-text)) 'minimax-m3)
                          ((and (string-match-p "\\[source_lang_code\\]" template-text)
                                (string-match-p "\\[target_lang_code\\]" template-text))
                           'translate-gemma)
                          ((string-match-p (regexp-quote "chat_format=llm-jp-harmony-v1") template-text)
                           'llm-jp-harmony)
                          ((and (string-match-p "Action:" template-text)
                                (string-match-p "```json" template-text))
                           'cohere-markdown)
                          ((and (string-match-p "｜DSML｜tool_calls>" template-text)
                                (string-match-p "｜Assistant｜" template-text)) 'deepseek-dsml-v4)
                          ((and (string-match-p "｜DSML｜ calls>" template-text)
                                (string-match-p "｜Assistant｜" template-text)) 'deepseek-dsml-v41)
                          ((and (string-match-p "｜DSML｜" template-text)
                                (string-match-p "｜Assistant｜" template-text)) 'deepseek-dsml)
                          ((string-match-p "｜DSML｜" template-text) 'dsml)
                          ((and (string-match-p "<|tool_call>" template-text)
                                (string-match-p "<|channel>" template-text)) 'gemma4)
                          ((and (string-match-p "<|tool_calls_section_begin|>" template-text)
                                (string-match-p "<|tool_call_begin|>" template-text))
                           'kimi-k2)
                          ((string-match-p "<|tool_call_start|>" template-text) 'lfm2)
                          ((string-match-p "<|ifm|im_start|>" template-text) 'k2-horizon)
                          ((and (string-match-p "<|open|>" template-text)
                                (string-match-p "<|end_of_msg|>" template-text)) 'kimi-k3)
                          ((and (string-match-p "<role>ASSISTANT</role>" template-text)
                                (string-match-p "<arg_key>" template-text)) 'ling3)
                          ((string-match-p "<|content_invoke_tool_json|>" template-text) 'inkling)
                          ((and (string-match-p "<|role_sep|>" template-text)
                                (string-match-p "<|message_sep|>" template-text)
                                (not (string-match-p "<|function_call|>" template-text)))
                           'gigachat-v3)
                          ((string-match-p "<|tools_prefix|>" template-text)
                           'apertus)
                          ((and (string-match-p "Tool usage guidelines:" template-text)
                                (string-match-p "<function name=\\\"" template-text))
                           'minicpm5)
                          ((string-match-p "<parameter=" template-text) 'qwen3-coder)
                          ((string-match-p "<function=" template-text) 'tagged)
                          ((string-match-p "<tool_call>" template-text) 'qwen3)
                          ((string-match-p "<tool_call" template-text) 'tagged)
                           ((or (string-match-p "<|assistant to=" template-text)
                                (string-match-p "<|start|>assistant to=" template-text)
                                (string-match-p "<|channel|>.*to=functions\\." template-text))
                            'harmony)
                           ((string-match-p "\\[TOOL_CALLS\\]" template-text) 'marked-json)
                           ((string-match-p "function_call\\|tool_call_start" template-text) 'python)
                           ((string-match-p "function\\|tool_calls" template-text) 'json)
                           (t 'generic))))
         (tool-name-vector
          (and (eq format 'functionary-v3-2) tool-names
               (vconcat (sort (copy-sequence tool-names) #'string<))))
         (tool-schema-set
          (when tool-names
            (let ((set (make-hash-table :test #'equal)))
              (dolist (tool tools set)
                (let* ((name (nl-llm-toolcall--declared-name tool))
                       (function (and (listp tool) (plist-get tool :function)))
                       (schema (or (and (listp function) (plist-get function :parameters))
                                   (and (listp tool) (plist-get tool :parameters)))))
                  (when (eq (gethash name set :missing) :missing)
                    (puthash name schema set))))))))
    (nl-llm-toolcall--make-parser :template template-text :format format
                                  :tools tools :tool-names tool-names
                                  :tool-name-set tool-name-set
                                  :tool-name-vector tool-name-vector
                                  :tool-schema-set tool-schema-set
                                  :tool-choice (plist-get plist :tool-choice)
                                  :parallel-tool-calls
                                  (if (plist-member plist :parallel-tool-calls)
                                      (plist-get plist :parallel-tool-calls) t)
                                  :reasoning-format (plist-get plist :reasoning-format)
                                  :thinking-enabled (if (plist-member plist :thinking-enabled)
                                                        (plist-get plist :thinking-enabled) t)
                                  :continue-final-message (plist-get plist :continue-final-message)
                                  :continuation-content (plist-get plist :continuation-content)
                                  :continuation-reasoning (plist-get plist :continuation-reasoning))))

(defun nl-llm-toolcall--selected-name (choice)
  "Return a specific tool name encoded by CHOICE, if any."
  (cond ((stringp choice) choice)
        ((and (listp choice) (listp (plist-get choice :function)))
         (plist-get (plist-get choice :function) :name))
        ((and (listp choice) (stringp (plist-get choice :name)))
         (plist-get choice :name))))

(defun nl-llm-toolcall--schema-for (parser name)
  "Return the declared JSON schema for NAME in PARSER, if supplied."
  (let ((set (nl-llm-toolcall-parser-tool-schema-set parser)))
    (if set
        (gethash name set)
      (let ((tool (cl-find-if (lambda (item)
                                (equal name (nl-llm-toolcall--declared-name item)))
                              (nl-llm-toolcall-parser-tools parser))))
        (when tool
          (let ((function (plist-get tool :function)))
            (or (and (listp function) (plist-get function :parameters))
                (plist-get tool :parameters))))))))

(defun nl-llm-toolcall--schema-type-p (value type)
  "Check VALUE against the simple JSON Schema TYPE string."
  (pcase type
    ("object" (or (null value)
                  (and (listp value) (or (null value) (keywordp (car value))))))
    ("array" (or (null value)
                 (and (listp value) (or (null value) (not (keywordp (car value)))))))
    ("string" (stringp value))
    ("integer" (integerp value))
    ("number" (numberp value))
    ("boolean" (memq value '(t :false)))
    ("null" (null value))
    (_ t)))

(defun nl-llm-toolcall--schema-valid-p (value schema)
  "Validate VALUE against the supported JSON Schema subset SCHEMA."
  (let* ((type (plist-get schema :type))
         (types (if (listp type) type (and type (list type))))
         (enum (plist-get schema :enum))
         (required (plist-get schema :required))
         (properties (plist-get schema :properties))
         (minimum (or (plist-get schema :minimum)
                      (plist-get schema :exclusiveMinimum)))
         (maximum (or (plist-get schema :maximum)
                      (plist-get schema :exclusiveMaximum)))
         (items (plist-get schema :items))
         (min-items (nl-llm-toolcall--harmony-xml-schema-count schema :minItems nil))
         (max-items (nl-llm-toolcall--harmony-xml-schema-count schema :maxItems nil))
         (min-length (nl-llm-toolcall--harmony-xml-schema-count schema :minLength nil))
         (max-length (nl-llm-toolcall--harmony-xml-schema-count schema :maxLength nil)))
    (and (or (null types)
             (cl-some (lambda (item) (nl-llm-toolcall--schema-type-p value item)) types))
         (or (null enum) (member value enum))
         (or (null minimum) (and (numberp value)
                                (if (plist-get schema :exclusiveMinimum)
                                    (> value minimum) (>= value minimum))))
         (or (null maximum) (and (numberp value)
                                (if (plist-get schema :exclusiveMaximum)
                                    (< value maximum) (<= value maximum))))
         (or (null items)
             (and (listp value)
                  (not (keywordp (car value)))
                  (cl-every (lambda (item) (nl-llm-toolcall--schema-valid-p item items)) value)))
         (or (null min-items) (and (listp value) (>= (length value) min-items)))
         (or (null max-items) (and (listp value) (<= (length value) max-items)))
         (or (null min-length) (and (stringp value) (>= (length value) min-length)))
         (or (null max-length) (and (stringp value) (<= (length value) max-length)))
         (or (null required)
             (and (listp value)
                  (cl-every (lambda (key)
                              (plist-member value (intern (concat ":" key))))
                            required)))
         (or (not (or (plist-member schema :properties)
                      (plist-member schema :additionalProperties)))
             (and (listp value)
                  (cl-loop for (key child) on properties by #'cddr
                           always (or (not (plist-member value key))
                                      (nl-llm-toolcall--schema-valid-p
                                       (plist-get value key) child)))
                  (cl-loop for (key child-value) on value by #'cddr
                           always
                           (or (plist-member properties key)
                               (or (not (plist-member schema :additionalProperties))
                                   (let ((additional (plist-get schema :additionalProperties)))
                                     (or (eq additional t)
                                         (and (listp additional)
                                              (nl-llm-toolcall--schema-valid-p
                                               child-value additional))))))))))))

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

(defun nl-llm-toolcall--find-close-tag (text delimiter start)
  "Find DELIMITER in TEXT after START, ignoring occurrences inside strings."
  (let ((i start) (quote nil) (escaped nil) (limit (- (length text) (length delimiter))) found)
    (while (and (<= i limit) (null found))
      (let ((char (aref text i)))
        (cond (escaped (setq escaped nil))
              ((and quote (= char ?\\)) (setq escaped t))
              ((memq char '(?\" ?'))
               (if (eq quote char) (setq quote nil)
                 (unless quote (setq quote char))))
              ((and (null quote)
                    (string= delimiter (substring text i (+ i (length delimiter)))))
               (setq found i))))
      (setq i (1+ i)))
    found))

(defun nl-llm-toolcall--call (id name args)
  (list :id (or id "") :name name :arguments args))

(defun nl-llm-toolcall--json-call (object)
  "Return a normalized tool-call plist for JSON OBJECT, or nil."
  (when (listp object)
    (let* ((nested (or (plist-get object :tool_call) (plist-get object :call)))
           (object (or nested object))
           (fn (or (plist-get object :function) object))
           (name (or (plist-get fn :name) (plist-get object :name)
                     (plist-get object :tool) (plist-get object :tool_name)
                     (plist-get object :function_name)))
           (args (or (plist-get fn :arguments) (plist-get fn :parameters)
                     (plist-get object :arguments) (plist-get object :parameters)))
           (id (plist-get object :id)))
      (unless (stringp name)
        (let ((entry (cl-loop for (key value) on object by #'cddr
                              unless (memq key '(:id :type :arguments :parameters))
                              return (cons key value))))
          (when entry (setq name (substring (symbol-name (car entry)) 1)
                            args (cdr entry)))))
      (when (and (stringp name) (stringp args))
        (let ((decoded (condition-case nil (json-parse-string args :object-type 'plist
                                                              :array-type 'list)
                         (error args))))
          (setq args decoded)))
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
                 (candidate (cond ((and (listp value) (plist-get value :tool_calls))
                                   (plist-get value :tool_calls))
                                  ((and (listp value) value (not (keywordp (car value)))) value)
                                  (t (list value)))))
            (dolist (obj candidate)
              (let ((call (nl-llm-toolcall--json-call obj)))
                (when call (push call calls) (push (cons start end) spans))))
            (setq i end)))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--gemma4-value (text start partial)
  "Parse one Gemma 4 dict VALUE at START in TEXT; return (VALUE . END)."
  (let ((size (length text)))
    (cl-labels
        ((skip (at)
           (while (and (< at size) (memq (aref text at) '(?\s ?\t ?\r ?\n)))
             (setq at (1+ at)))
           at)
         (quoted (at delimiter)
           (let ((end (string-match (regexp-quote delimiter) text (+ at (length delimiter)))))
             (unless end (signal 'end-of-file nil))
            (list (substring text (+ at (length delimiter)) end)
                  (+ end (length delimiter)))))
         (quoted-key (at delimiter)
           (condition-case nil
               (let ((key (quoted at delimiter)))
                 (unless (string-empty-p (car key))
                   (cons (car key) (cadr key))))
             (error nil)))
         (bare-key (at)
           (let ((end at))
             (while (and (< end size) (not (memq (aref text end) '(?: ?}))))
               (setq end (1+ end)))
             (when (= end at) (signal 'invalid-read-syntax (list "empty Gemma 4 key")))
             (cons (substring text at end) end)))
         (key-at (at)
           (cond ((string-prefix-p "<|\"|>" (substring text at))
                  (or (quoted-key at "<|\"|>") (bare-key at)))
                 ((memq (aref text at) '(?\" ?'))
                  (or (quoted-key at (char-to-string (aref text at)))
                      (bare-key at)))
                 (t (bare-key at))))
         (dict (at)
           (setq at (skip (1+ at)))
           (let (properties done)
             (while (not done)
               (setq at (skip at))
               (if (and (< at size) (= (aref text at) ?}))
                   (setq done t at (1+ at))
                 (let* ((key (key-at at)) (name (car key)) (after-key (skip (cdr key))))
                   (unless (and (< after-key size) (= (aref text after-key) ?:))
                     (signal 'invalid-read-syntax (list "missing Gemma 4 colon")))
                   (let* ((value (parse (skip (1+ after-key))))
                          (next (skip (cadr value))))
                     (push (intern (concat ":" name)) properties)
                     (push (car value) properties)
                     (setq at (if (and (< next size) (= (aref text next) ?,))
                                  (1+ next) next))))))
             (list (nreverse properties) at)))
         (array-value (at)
           (setq at (skip (1+ at)))
           (let (values done)
             (while (not done)
               (setq at (skip at))
               (if (and (< at size) (= (aref text at) ?\]))
                   (setq done t at (1+ at))
                 (let* ((value (parse at)) (next (skip (cadr value))))
                   (push (car value) values)
                   (setq at (if (and (< next size) (= (aref text next) ?,))
                                (1+ next) next)))))
             (list (nreverse values) at)))
         (parse (at)
           (setq at (skip at))
           (cond ((>= at size) (signal 'end-of-file nil))
                 ((= (aref text at) ?{) (dict at))
                 ((= (aref text at) ?\[) (array-value at))
                 ((string-prefix-p "<|\"|>" (substring text at)) (quoted at "<|\"|>"))
                 ((memq (aref text at) '(?\" ?')) (quoted at (char-to-string (aref text at))))
                 (t (let ((end at))
                      (while (and (< end size) (not (memq (aref text end) '(?, ?} ?\] ?\s ?\t ?\r ?\n))))
                        (setq end (1+ end)))
                      (when (= end at) (signal 'invalid-read-syntax (list "empty Gemma 4 value")))
                      (let* ((raw (substring text at end))
                             (value
                              (condition-case nil
                                  (json-parse-string raw :object-type 'plist :array-type 'list
                                                     :null-object nil :false-object :false)
                                (error :invalid))))
                        (unless (or (null value) (memq value '(t :false)) (numberp value))
                          (signal 'invalid-read-syntax (list "invalid Gemma 4 value")))
                        (list value end)))))))
      (condition-case nil
          (let* ((value (parse start)) (end (skip (cadr value))))
            (if (or (= end size) (string-prefix-p "<tool_call|>" (substring text end)))
                value
              (if partial nil value)))
        (end-of-file (unless partial (signal 'invalid-read-syntax (list "incomplete Gemma 4 value"))))
        (error (unless partial (signal 'invalid-read-syntax (list "invalid Gemma 4 value"))))))))

(defun nl-llm-toolcall--scan-gemma4 (parser text partial)
  "Scan Gemma 4 `<|tool_call>' dict calls in TEXT using PARSER's tools."
  (let ((at 0) calls spans invalid)
    (while (string-match (regexp-quote "<|tool_call>") text at)
      (let* ((start (match-beginning 0)) (body (match-end 0))
             (close (string-match (regexp-quote "<tool_call|>") text body))
             (name-start (+ body (length "call:")))
             (object-open (and close (string-prefix-p "call:" (substring text body))
                               (string-match "{" text name-start)))
             (name-text (and object-open (substring text name-start object-open)))
             (name (and name-text
                        (gethash name-text (nl-llm-toolcall-parser-tool-name-set parser))
                        name-text))
             (object-start (and name object-open))
             (parsed (and object-start
                          (condition-case nil
                              (nl-llm-toolcall--gemma4-value text object-start partial)
                            (error nil)))))
        (if (or (null close) (null parsed) (> (cadr parsed) close))
            (progn
              (when (not partial)
                (setq invalid t))
              (setq at (length text)))
          (push (nl-llm-toolcall--call nil name (car parsed)) calls)
          (push (cons start (+ close (length "<tool_call|>"))) spans)
          (setq at (+ close (length "<tool_call|>"))))))
    (list (nreverse calls) (nreverse spans) invalid)))

(defun nl-llm-toolcall--scan-functionary-v3-2 (text partial)
  "Scan Functionary v3.2 recipient lines and JSON argument objects in TEXT."
  (let ((at 0) calls spans invalid)
    (while (< at (length text))
      (let ((start (string-match "\\(?:>>>\\)?\\([^\n\r]+\\)\n" text at)))
        (if (not (and start (= start at)))
            (setq at (length text))
          (let* ((name (match-string 1 text))
                 (body (match-end 0)))
            (if (string= name "all")
                (let ((trigger (string-match ">>>" text body)))
                  (setq at (or trigger (length text))))
              (let* ((object (string-match "[ \t\r\n]*{" text body))
                     (begin (and object (match-end 0)))
                     (json-start (and begin (1- begin)))
                     (end (and json-start
                               (nl-llm-toolcall--find-end text json-start ?{ ?})))
                     (args (and end
                                (nl-llm-toolcall--json-read
                                 (substring text json-start end)))))
                (if (and end (listp args))
                    (progn
                      (push (nl-llm-toolcall--call nil name args) calls)
                      (push (cons start end) spans)
                      (setq at end))
                  (progn
                    (unless partial (setq invalid t))
                    (setq at (length text))))))))))
    (list (nreverse calls) (nreverse spans) invalid)))

(defun nl-llm-toolcall--scan-olala (text)
  "Scan Olala `<toolcalls>' sections in TEXT."
  (let ((at 0) calls spans)
    (while (string-match "<|channel_start|>tools<|content|>[ \t\r\n]*<toolcalls>" text at)
      (let* ((start (match-beginning 0))
             (body (match-end 0))
             (section-end (string-match "</toolcalls>[ \t\r\n]*<|channel_end|>" text body))
             (cursor body))
        (if (null section-end)
            (setq at (length text))
          (while (string-match "<call id=\"\\([^\"]+\\)\">[ \t\r\n]*<name>\\([^<]+\\)</name>[ \t\r\n]*<arguments>" text cursor)
            (let* ((id (match-string 1 text)) (name (match-string 2 text))
                   (arg-start (match-end 0))
                   (arg-end (string-match "</arguments>" text arg-start))
                   (json-end (and arg-end (nl-llm-toolcall--find-end text arg-start ?{ ?})))
                   (call-end (and arg-end (string-match "</call>" text arg-end)))
                   (args (and json-end (nl-llm-toolcall--json-read (substring text arg-start json-end)))))
              (when (and args call-end (<= json-end arg-end))
                (push (nl-llm-toolcall--call id name args) calls))
              (setq cursor (or call-end section-end))))
          (push (cons start (+ section-end (length "</toolcalls>"))) spans)
          (setq at (+ section-end (length "</toolcalls>"))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--olala-open-channel-start (text)
  "Return the start of the last unclosed Olala analysis, final, or tools channel."
  (let ((cursor 0) open)
    (while (string-match "<|channel_start|>\\(?:analysis\\|final\\|tools\\)<|content|>"
                         text cursor)
      (let ((start (match-beginning 0)) (body (match-end 0)))
        (if (string-match (regexp-quote "<|channel_end|>") text body)
            (setq cursor (match-end 0))
          (setq open start cursor (length text)))))
    open))

(defun nl-llm-toolcall--minimax-children (text ns schema &optional root-schema)
  "Parse direct namespaced XML children in TEXT using namespace NS."
  (let ((prefix (concat ns "<")) (cursor 0) children start)
    (while (setq start (string-search prefix text cursor))
      (let* ((name-start (+ start (length prefix)))
             (name-end name-start))
        (while (and (< name-end (length text))
                    (let ((char (aref text name-end)))
                      (or (and (>= char ?a) (<= char ?z))
                          (and (>= char ?A) (<= char ?Z))
                          (and (>= char ?0) (<= char ?9))
                          (memq char '(?. ?_ ?-))
                          (and (> char 127)
                               (string-match-p "\\`[[:alnum:]]\\'"
                                               (char-to-string char))))))
          (setq name-end (1+ name-end)))
        (if (and (> name-end name-start) (< name-end (length text))
                 (= (aref text name-end) ?>))
            (let* ((key (substring text name-start name-end))
                   (value-start (1+ name-end))
                   (closing (concat ns "</" key ">"))
                   (close (string-search closing text value-start)))
              (if close
                  (progn
                    (push (cons (intern (concat ":" key))
                                (nl-llm-toolcall--minimax-value
                                 (substring text value-start close) ns
                                 (if (equal key "item") (plist-get schema :items)
                                   (plist-get (plist-get schema :properties)
                                              (intern (concat ":" key))))
                                 root-schema)) children)
                    (setq cursor (+ close (length closing))))
                (setq cursor (length text))))
          (setq cursor name-end))))
    (nreverse children)))

(defun nl-llm-toolcall--minimax-schema-pointer (root ref)
  "Resolve local JSON schema pointer REF within ROOT."
  (when (and (stringp ref) (string-prefix-p "#/" ref))
    (let ((value root))
      (dolist (raw (split-string (substring ref 2) "/"))
        (let ((part (replace-regexp-in-string
                     "~0" "~" (replace-regexp-in-string "~1" "/" raw t t) t t)))
          (setq value
                (cond ((hash-table-p value) (gethash part value))
                      ((and (listp value) (keywordp (car value)))
                       (plist-get value (intern (concat ":" part))))
                      ((and (listp value) (consp (car value)))
                       (cdr (assoc part value)))
                      ((and (listp value) (string-match-p "\\`[0-9]+\\'" part)
                            (< (string-to-number part) (length value)))
                       (nth (string-to-number part) value))
                      ((and (vectorp value) (string-match-p "\\`[0-9]+\\'" part)
                            (< (string-to-number part) (length value)))
                       (aref value (string-to-number part)))
                      (t nil)))))
      value)))

(defun nl-llm-toolcall--minimax-schema-any-p (schema)
  "Return non-nil when SCHEMA is unconstrained JSON Schema."
  (and (listp schema)
       (not (or (plist-member schema :type) (plist-member schema :const)
                (plist-member schema :enum) (plist-member schema :properties)
                (plist-member schema :items) (plist-member schema :oneOf)
                (plist-member schema :anyOf) (plist-member schema :allOf)
                (plist-member schema :$ref)))))

(defun nl-llm-toolcall--minimax-may-be-string-p (schema root &optional visited)
  "Return whether MiniMax schema NODE can accept a string value in ROOT."
  (let* ((type (plist-get schema :type))
         (ref (plist-get schema :$ref))
         (target (and ref (not (member ref visited))
                      (nl-llm-toolcall--minimax-schema-pointer root ref))))
    (or (equal type "string")
        (and (listp type) (member "string" type))
        (stringp (plist-get schema :const))
        (cl-some #'stringp (plist-get schema :enum))
        (and target (nl-llm-toolcall--minimax-may-be-string-p
                     target root (cons ref visited)))
        (cl-some (lambda (child)
                   (nl-llm-toolcall--minimax-may-be-string-p child root visited))
                 (append (plist-get schema :anyOf) (plist-get schema :oneOf)))
        (and (plist-get schema :allOf)
             (cl-every (lambda (child)
                         (or (nl-llm-toolcall--minimax-schema-any-p child)
                             (nl-llm-toolcall--minimax-may-be-string-p child root visited)))
                       (plist-get schema :allOf))
             (cl-some (lambda (child)
                        (not (nl-llm-toolcall--minimax-schema-any-p child)))
                      (plist-get schema :allOf))))))

(defun nl-llm-toolcall--minimax-schema-matches-p (schema text ns root)
  "Return whether MiniMax schema SCHEMA describes the XML value TEXT."
  (let* ((type (plist-get schema :type))
         (children (and (string-search (concat ns "<") text)
                        (nl-llm-toolcall--minimax-children text ns schema root)))
         (names (mapcar #'car children))
         (required (plist-get schema :required)))
    (cond
     ((equal type "array")
      (and (or (null names) (cl-every (lambda (name) (eq name :item)) names))
           (or names (not (numberp (plist-get schema :minItems)))
               (<= (plist-get schema :minItems) 0))))
     ((equal type "object")
      (or (and names (not (cl-every (lambda (name) (eq name :item)) names)))
          (and (null names) (null required))))
     ((equal type "string") t)
     ((equal type "integer")
      (string-match-p "\\`[-+]?[0-9]+\\'" (string-trim text)))
     ((equal type "number")
      (string-match-p "\\`[-+]?[0-9]+\\(?:\\.[0-9]+\\)?\\(?:[eE][-+]?[0-9]+\\)?\\'"
                      (string-trim text)))
     ((equal type "boolean") (member (string-trim text) '("true" "false")))
     ((equal type "null") (equal (string-trim text) "null"))
     ((and (listp type) type)
      (cl-some (lambda (candidate)
                 (nl-llm-toolcall--minimax-schema-matches-p
                  (plist-put (copy-sequence schema) :type candidate) text ns root)) type))
     (t t))))

(defun nl-llm-toolcall--minimax-select-schema (schema text ns root)
  "Select the branch of SCHEMA that matches MiniMax XML value TEXT."
  (let ((ref (plist-get schema :$ref)))
    (if ref
        (or (nl-llm-toolcall--minimax-schema-pointer root ref) schema)
      (let ((choices (append (plist-get schema :oneOf) (plist-get schema :anyOf))))
        (or (and choices
                 (cl-find-if (lambda (choice)
                               (nl-llm-toolcall--minimax-schema-matches-p
                                choice text ns root)) choices))
            schema)))))

(defun nl-llm-toolcall--minimax-value (text ns &optional schema root-schema)
  "Convert MiniMax M3 XML TEXT to a scalar, object, or repeated-item array."
  (let* ((value (string-trim text))
         (root (or root-schema schema))
         (schema (nl-llm-toolcall--minimax-select-schema schema value ns root))
         (children (and (not (nl-llm-toolcall--minimax-may-be-string-p schema root))
                        (string-search (concat ns "<") value)
                        (nl-llm-toolcall--minimax-children value ns schema root))))
      (cond (children
             (if (cl-every (lambda (child) (eq (car child) :item)) children)
                 (mapcar #'cdr children)
               (let (object)
                 (dolist (child children)
                   (push (car child) object)
                   (push (cdr child) object))
                 (nreverse object))))
            ((member (plist-get schema :type) '("object" "array")) nil)
            ((string-empty-p value) "")
            ((equal (plist-get schema :type) "string") value)
            ((equal (plist-get schema :type) "integer")
             (string-to-number value))
            ((equal (plist-get schema :type) "number")
             (string-to-number value))
            ((equal (plist-get schema :type) "boolean")
             (if (equal value "true") t :false))
            ((equal (plist-get schema :type) "null") nil)
          ((member value '("true" "false" "null"))
           (cond ((string= value "true") t) ((string= value "false") :false) (t nil)))
          ((string-match-p "\\`[-+]?[0-9]+\\(?:\\.[0-9]+\\)?\\(?:[eE][-+]?[0-9]+\\)?\\'" value)
           (nl-llm-toolcall--value value))
          ((or (string-prefix-p "{" value) (string-prefix-p "[" value))
           (condition-case nil (nl-llm-toolcall--json-read value) (error value)))
            (t value))))

(defun nl-llm-toolcall--scan-minimax-m3 (parser text)
  "Scan MiniMax M3 namespaced invoke calls in TEXT."
  (let* ((ns-text "]<]minimax[>[")
         (start-text (concat ns-text "<tool_call>"))
         (end-text (concat ns-text "</tool_call>"))
         (invoke-text (concat ns-text "<invoke name=\""))
         (invoke-close (concat ns-text "</invoke>"))
         (at 0) start calls spans)
    (while (setq start (string-search start-text text at))
      (let* ((body (+ start (length start-text)))
             (end (string-search end-text text body))
             (cursor body) invoke-start)
        (if (null end) (setq at (length text))
          (while (setq invoke-start (string-search invoke-text text cursor))
            (let* ((name-start (+ invoke-start (length invoke-text)))
                   (name-end (string-search "\"" text name-start)))
              (if (and name-end (< (1+ name-end) (length text))
                       (= (aref text (1+ name-end)) ?>))
                  (let* ((name (substring text name-start name-end))
                         (arg-start (+ name-end 2))
                         (invoke-end (string-search invoke-close text arg-start))
                         (schema (nl-llm-toolcall--schema-for parser name)))
                    (if (and invoke-end (< invoke-end end))
                        (progn
                          (push (nl-llm-toolcall--call
                                 nil name
                                 (let ((arguments (substring text arg-start invoke-end)))
                                   (unless (string-empty-p (string-trim arguments))
                                     (nl-llm-toolcall--minimax-value
                                      arguments ns-text schema schema))))
                                calls)
                          (setq cursor (+ invoke-end (length invoke-close))))
                      (setq cursor end)))
                (setq cursor (1+ invoke-start)))))
          (push (cons start (min (length text) (+ end (length end-text)))) spans)
          (setq at (min (length text) (+ end (length end-text)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-command7 (text partial)
  "Scan Command7 action arrays from TEXT, returning calls and spans."
  (let ((calls nil) (spans nil) (cursor 0))
    (while (string-match "<|START_ACTION|>" text cursor)
      (let* ((start (match-beginning 0))
             (body-start (match-end 0))
             (end-marker (string-match "<|END_ACTION|>" text body-start)))
        (if (null end-marker)
            (setq cursor (length text))
          (let* ((span-end (+ end-marker (length "<|END_ACTION|>")))
                 (values (nl-llm-toolcall--json-read
                          (substring text body-start end-marker)))
                 (before (length calls)))
            (when (listp values)
              (dolist (value values)
                (when (listp value)
                  (let ((id (plist-get value :tool_call_id))
                        (name (plist-get value :tool_name))
                        (args (plist-get value :parameters)))
                    (when (and (stringp id) (stringp name))
                      (push (nl-llm-toolcall--call id name args) calls)))))
              (let ((added (- (length calls) before)))
                (cond ((> added 0)
                       (dotimes (_ added) (push (cons start span-end) spans)))
                      ((not partial) (push (cons start span-end) spans)))))
            (setq cursor span-end)))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--muse-parameter-value (raw property root)
  "Convert Muse XML RAW according to PROPERTY within ROOT."
  (let* ((trimmed (string-trim raw))
         (value (nl-llm-toolcall--json-read trimmed))
         (types (plist-get property :type)))
    (cond ((and (equal types "string") (not (stringp value))) trimmed)
          ((and (nl-llm-toolcall--schema-valid-p value property) property) value)
          ((and property (nl-llm-toolcall--minimax-may-be-string-p property root))
           (if (stringp value) value trimmed))
          (t value))))

(defun nl-llm-toolcall--muse-next-header (parser text start)
  "Find the next declared Muse recipient header in TEXT at or after START."
  (let ((names (nl-llm-toolcall-parser-tool-name-set parser))
        (assistant-prefix "<|start|>assistant")
        (search start) header)
    (while (and (not header) names (< search (length text)))
      (let ((to (string-search " to=" text search)))
        (if (null to)
            (setq search (length text))
          (let ((name-start (+ to 4))
                (message (string-search "<|message|>" text (+ to 4))))
            (if (null message)
                (setq search (length text))
              (let* ((name (substring text name-start message))
                     (prefix-start (- to (length assistant-prefix)))
                     (start (if (and (>= prefix-start search)
                                     (string= assistant-prefix
                                              (substring text prefix-start to)))
                                prefix-start to)))
                (if (gethash name names)
                    (setq header (list start (+ message (length "<|message|>")) name))
                  (setq search (+ message (length "<|message|>"))))))))))
    header))

(defun nl-llm-toolcall--scan-muse (parser text partial)
  "Scan Muse recipient turns and ATEM calls in TEXT."
  (let ((cursor 0) calls spans)
    (while (< cursor (length text))
      (let ((header
             (nl-llm-toolcall--muse-next-header parser text cursor)))
       (if (null header)
           (setq cursor (length text))
        (let* ((start (nth 0 header))
             (header-end (nth 1 header))
             (recipient (nth 2 header))
             (open (string-match (regexp-quote "<atem:function_calls>") text header-end))
             (block-close (and open (string-match
                                     (regexp-quote "</atem:function_calls>") text open))))
        (if (or (null open) (null block-close)
                (not (string-match-p "\\`[ \t\r\n]*\\'"
                                     (substring text header-end open))))
            (setq cursor (if (and partial open (null block-close))
                             (length text) (max header-end (or open header-end))))
          (let* ((block-open (+ open (length "<atem:function_calls>")))
                 (span-end (+ block-close (length "</atem:function_calls>")))
                 (body (substring text block-open block-close))
                 (at 0))
            (while (string-match "<atem:invoke name=\"\\([^\"]+\\)\">" body at)
              (let* ((name (match-string 1 body))
                     (args-start (match-end 0))
                     (invoke-end (string-match (regexp-quote "</atem:invoke>") body args-start)))
                (if (null invoke-end)
                    (setq at (length body))
                  (when (equal name recipient)
                    (let* ((schema (nl-llm-toolcall--schema-for parser name))
                           (properties (plist-get schema :properties))
                           (arguments nil) (param-at args-start))
                      (while (string-match "<atem:parameter name=\"\\([^\"]+\\)\">"
                                           body param-at)
                        (let* ((key (match-string 1 body))
                               (value-start (match-end 0))
                               (value-end (string-match
                                           (regexp-quote "</atem:parameter>") body value-start)))
                          (if (or (null value-end) (>= value-end invoke-end))
                              (setq param-at (length body))
                            (let* ((property (plist-get properties (intern (concat ":" key))))
                                   (value (nl-llm-toolcall--muse-parameter-value
                                           (substring body value-start value-end) property schema)))
                              (push (intern (concat ":" key)) arguments)
                              (push value arguments)
                              (setq param-at (+ value-end (length "</atem:parameter>")))))))
                      (push (nl-llm-toolcall--call nil name (nreverse arguments)) calls)
                      (push (cons start span-end) spans)))
                  (setq at (+ invoke-end (length "</atem:invoke>"))))))
            (setq cursor span-end)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-cohere-markdown (text)
  "Scan Cohere markdown `Action:` JSON blocks in TEXT."
  (let ((cursor 0) calls spans)
    (while (string-match "Action:[ \t\r\n]*```json[ \t\r\n]*\\(\\[\\)" text cursor)
      (let* ((start (match-beginning 0))
             (json-start (match-beginning 1))
             (json-end (nl-llm-toolcall--find-end text json-start ?\[ ?\]))
             (fence (and json-end (string-match "```" text json-end))))
        (if (null fence)
            (setq cursor (length text))
          (let* ((end (+ fence 3))
                 (found (nl-llm-toolcall--scan-json
                         (substring text json-start json-end))))
            (dolist (call (car found))
              (push call calls)
              (push (cons start end) spans))
            (setq cursor end)))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--nested-functions (body)
  "Return ordered (NAME . ARGUMENT-TEXT) entries in a tool-call BODY."
  (let ((at 0) entries)
    (while (string-match "<function=\\([^>]+\\)>" body at)
      (let* ((name (match-string 1 body))
             (start (match-end 0))
             (end (nl-llm-toolcall--find-close-tag body "</function>" start)))
        (if (null end)
            (setq at (length body))
          (push (cons name (substring body start end)) entries)
          (setq at (+ end (length "</function>"))))))
    (nreverse entries)))

(defun nl-llm-toolcall--scan-tagged (text &optional partial)
  "Scan common XML and function marker formats in TEXT."
  (let ((i 0) calls spans)
    (while (string-match "<\\(?:tool_call\\|function=\\([^>]+\\)\\|invoke name=\"\\([^\"]+\\)\"\\)>?" text i)
      (let* ((start (match-beginning 0)) (head-end (match-end 0))
             (head (match-string 0 text))
             (tagged-name (or (match-string 1 text) (match-string 2 text)))
             (close-tag (cond ((string-prefix-p "<tool_call" head) "</tool_call>")
                              ((string-prefix-p "<invoke" head) "</invoke>")
                              (t "</function>")))
             (close-match (nl-llm-toolcall--find-close-tag text close-tag head-end))
             (close (or close-match (length text)))
             (close-end (if close-match (+ close-match (length close-tag)) close))
             (body (string-trim (substring text head-end close)))
             (nested (and (string-prefix-p "<function=" body)
                          (nl-llm-toolcall--nested-functions body)))
             (json-call (and (string-prefix-p "<tool_call" head)
                             (string-match-p "\\`{" body)
                             (nl-llm-toolcall--json-call
                              (nl-llm-toolcall--json-read body))))
             (name tagged-name) (args nil))
        (when (and (null name) (null nested)
                   (string-match "<function=\\([^>]+\\)>" body))
          (let* ((function-name (match-string 1 body))
                 (function-start (match-end 0))
                 (function-end (or (string-match "</function>" body function-start) (length body))))
            (setq name function-name
                  body (substring body function-start function-end))))
        (unless (or name nested)
          (when (string-match "\\`\\([^<[:space:]{]+\\)\\(?:[[:space:]]+\\|[[:space:]]*\\)" body)
            (setq name (match-string 1 body) body (substring body (match-end 0)))))
        (when (stringp name) (setq name (string-trim name)))
        (when close-match
          (cond
           (nested
            (dolist (entry nested)
              (push (nl-llm-toolcall--call
                     nil (car entry) (nl-llm-toolcall--tagged-arguments (cdr entry))) calls)
              (push (cons start close-end) spans)))
           (json-call (push json-call calls) (push (cons start close-end) spans))
           ((and (stringp name) (not (string-empty-p name)))
            (setq args (nl-llm-toolcall--tagged-arguments body))
            (push (nl-llm-toolcall--call nil name args) calls)
            (push (cons start close-end) spans))))
        (setq i (max head-end (if (and partial (null close-match)) (length text) close-end)))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-minicpm5 (parser text &optional partial)
  "Scan MiniCPM5 XML function calls in TEXT using declared tool schemas."
  (ignore partial)
  (let ((at 0) calls spans)
    (while (string-match "<function name=\\\"\\([^\\\"]+\\)\\\">" text at)
      (let* ((start (match-beginning 0))
             (name (match-string 1 text))
             (body-start (match-end 0))
             (close (nl-llm-toolcall--minicpm5-function-end text body-start)))
        (if (null close)
            (setq at (length text))
          (let* ((schema (nl-llm-toolcall--schema-for parser name))
                 (properties (plist-get schema :properties))
                 (body (substring text body-start close)) (args nil) (pos 0))
            (while (string-match "<param name=\\\"\\([^\\\"]+\\)\\\">" body pos)
              (let* ((key (match-string 1 body))
                     (value-start (match-end 0))
                     (cdata (and (<= (+ value-start 9) (length body))
                                 (string= "<![CDATA["
                                          (substring body value-start (+ value-start 9)))))
                     (value-start (if cdata (+ value-start 9) value-start))
                     (value-end (if cdata (string-match "]]>" body value-start)
                                  (string-match "</param>" body value-start)))
                     (close-end (and value-end (string-match "</param>" body
                                                              (if cdata (+ value-end 3) value-end))))
                     (property (plist-get properties (intern (concat ":" key)))))
                (if (null close-end)
                    (setq pos (length body))
                  (let* ((raw (substring body value-start value-end))
                         (value (if (or cdata (equal "string" (plist-get property :type)))
                                    raw
                                  (nl-llm-toolcall--value (string-trim raw)))))
                    (push (intern (concat ":" key)) args)
                    (push value args)
                    (setq pos (+ close-end (length "</param>")))))))
            (push (nl-llm-toolcall--call "" name (nreverse args)) calls)
            (push (cons start (+ close (length "</function>"))) spans)
            (setq at (+ close (length "</function>")))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--minicpm5-function-end (text start)
  "Find MiniCPM5's outer function close in TEXT after START, skipping CDATA."
  (let ((at start) close cdata)
    (while (and (not close)
                (setq close (string-match "</function>" text at))
                (setq cdata (string-match "<!\\[CDATA\\[" text at))
                (< cdata close))
      (let ((end (string-match "]]>" text (+ cdata 9))))
        (setq at (if end (+ end 3) (length text)) close nil)))
    close))

(defun nl-llm-toolcall--scan-gigachat-v3 (text &optional partial)
  "Scan GigaChat v3 tool-call blocks in TEXT."
  (let* ((marker "<|message_sep|>\n\nfunction call<|role_sep|>\n")
         (at (string-match (regexp-quote marker) text)) calls spans)
    (when at
      (let* ((start (+ at (length marker)))
             (end (nl-llm-toolcall--find-end text start ?{ ?}))
             (raw (and end (substring text start end)))
             (object (and raw (nl-llm-toolcall--json-read raw)))
             (call (and object (nl-llm-toolcall--json-call object))))
        (when (and call (or (not partial)
                            (condition-case nil (progn (ignore (json-parse-string raw)) t)
                              (error nil))))
          (push call calls)
          (push (cons at end) spans))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-apertus (text &optional partial)
  "Scan Apertus 1.5 JSON function arrays in TEXT."
  (let ((at (string-match (regexp-quote "<|tools_prefix|>") text)) calls spans)
    (when at
      (let* ((array-start (string-match "\\[" text (+ at (length "<|tools_prefix|>"))))
             (array-end (and array-start (nl-llm-toolcall--find-end text array-start ?\[ ?\])))
             (raw (and array-start (substring text array-start array-end)))
             (value (and raw (nl-llm-toolcall--json-read raw)))
             (items (and (listp value) value (not (keywordp (car value))) value))
             (suffix (and array-end (string-match (regexp-quote "<|tools_suffix|>") text array-end)))
             (span-end (or (and suffix (+ suffix (length "<|tools_suffix|>"))) array-end (length text))))
        (dolist (item items)
          (let ((call (nl-llm-toolcall--json-call item)))
            (when call
              (push call calls)
              (push (cons at span-end) spans))))
        (when (and partial array-start (null array-end) (null calls))
          (let ((fragment (substring text array-start)))
            (when (string-match "\\`\\[[ \t\r\n]*{[ \t\r\n]*\"\\([^\"]+\\)\"[ \t\r\n]*:[ \t\r\n]*{"
                                fragment)
              (let ((name (match-string 1 fragment))
                    (args-start (1- (match-end 0))))
                (push (nl-llm-toolcall--call "" name (substring fragment args-start)) calls)
                (push (cons at (length text)) spans)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--k2-xml-value (parser name key raw)
  "Decode K2 Horizon XML argument RAW using the declared schema for NAME."
  (let* ((schema (nl-llm-toolcall--schema-for parser name))
         (properties (plist-get schema :properties))
         (property (plist-get properties (intern (concat ":" key))))
         (type (plist-get property :type))
         (types (if (listp type) type (and type (list type))))
         (raw (string-trim raw)))
    (if (member "string" types)
        raw
      (condition-case nil (nl-llm-toolcall--json-read raw) (error raw)))))

(defun nl-llm-toolcall--scan-k2-horizon (parser text partial)
  "Scan K2 Horizon XML and JSON tool sections in TEXT."
  (let ((cursor 0) (section-open "<ifm|tool_calls>")
        (section-close "</ifm|tool_calls>")
        (call-open "<ifm|tool_call>") (call-close "</ifm|tool_call>") calls spans)
    (while (setq cursor (string-search section-open text cursor))
      (let* ((section-start cursor)
             (body-start (+ section-start (length section-open)))
             (section-end (string-search section-close text body-start)))
        (if (null section-end)
            (setq cursor (length text))
          (let ((search body-start))
            (while (setq search (string-search call-open text search))
              (let* ((body-start (+ search (length call-open)))
                     (call-end (string-search call-close text body-start)))
                (if (or (null call-end) (>= call-end section-end))
                    (setq search section-end)
                  (let* ((raw (string-trim (substring text body-start call-end)))
                         (json-p (and (> (length raw) 0) (= (aref raw 0) ?{)))
                         (object (and json-p (nl-llm-toolcall--json-read raw)))
                         (name (if json-p (and (listp object) (plist-get object :name))
                                 (car (split-string raw "\n"))))
                         (arguments
                          (if json-p
                              (and (listp object) (plist-get object :arguments))
                            (let ((at 0) result)
                              (while (string-match (regexp-quote "<ifm|arg_key>") raw at)
                                (let* ((key-start (match-end 0))
                                       (key-end (string-match (regexp-quote "</ifm|arg_key>") raw key-start))
                                       (value-tag (and key-end
                                                       (string-match (regexp-quote "<ifm|arg_value>") raw key-end)))
                                       (value-start (and value-tag (match-end 0)))
                                       (value-end (and value-start
                                                       (string-match (regexp-quote "</ifm|arg_value>") raw value-start))))
                                  (if (null value-end)
                                      (setq at (length raw))
                                    (let ((key (string-trim (substring raw key-start key-end)))
                                          (value (substring raw value-start value-end)))
                                      (push (intern (concat ":" key)) result)
                                      (push (nl-llm-toolcall--k2-xml-value
                                             parser name key value)
                                            result)
                                      (setq at (+ value-end (length "</ifm|arg_value>")))))))
                              (nreverse result)))))
                    (when (and (stringp name)
                               (or (not json-p)
                                   (and (listp object) (plist-member object :arguments))))
                      (push (nl-llm-toolcall--call nil (string-trim name) arguments) calls))
                    (setq search (+ call-end (length call-close)))))))
            (when (or calls (not partial))
              (push (cons section-start (+ section-end (length section-close))) spans))
            (setq cursor (+ section-end (length section-close)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-inkling (text &optional partial parallel)
  "Scan Inkling JSON tool blocks in TEXT."
  (ignore partial)
  (let ((at 0) (header-search 0) (last-header nil) calls spans)
    (while (string-match (regexp-quote "<|content_invoke_tool_json|>") text at)
      (let* ((marker (match-beginning 0))
             (json-start (string-match "{" text (match-end 0)))
             (json-end (and json-start (nl-llm-toolcall--find-end text json-start ?{ ?}))))
        (if (null json-end)
            (setq at (length text))
          (let* ((raw (substring text json-start json-end))
                 (object (nl-llm-toolcall--json-read raw))
                 (name (and (listp object) (plist-get object :name)))
                 (args-present (and (listp object) (plist-member object :args)))
                 (arguments (and args-present (plist-get object :args)))
                 (header (progn
                           (while (and (< header-search marker)
                                       (string-match (regexp-quote "<|message_model|>")
                                                     text header-search)
                                       (< (match-beginning 0) marker))
                             (setq last-header (match-beginning 0)
                                   header-search (match-end 0)))
                           (when (< header-search marker) (setq header-search marker))
                           last-header))
                 (start (or header marker))
                 (end-marker (string-match (regexp-quote "<|end_message|>") text json-end))
                 (end (if end-marker (+ end-marker (length "<|end_message|>")) json-end)))
            (when (and (stringp name) args-present)
              (push (nl-llm-toolcall--call "" name arguments) calls)
              (push (cons start end) spans))
            (setq at (if parallel (max (1+ marker) end) (length text)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-kimi-k3 (parser text partial)
  "Scan Kimi K3 XTML tool sections in TEXT using PARSER's tool schemas."
  (let ((section (string-match (regexp-quote "<|open|>tools<|sep|>") text)) calls spans)
    (when section
      (let* ((body (+ section (length "<|open|>tools<|sep|>")))
             (section-end (string-match (regexp-quote "<|close|>tools<|sep|>") text body))
             (limit (or section-end (length text))) (at body))
        (while (string-match (regexp-quote "<|open|>call tool=\"") text at)
          (let* ((open (match-beginning 0))
                 (name-start (match-end 0))
                 (name-end (string-match "\\\"" text name-start))
                 (sep (and name-end (string-match (regexp-quote "<|sep|>") text name-end)))
                 (close (and sep (string-match (regexp-quote "<|close|>call<|sep|>") text sep))))
            (if (or (null close) (>= open limit))
                (setq at limit)
              (let* ((name (substring text name-start name-end)) (pos sep) args)
                (while (and (< pos close)
                            (string-match (regexp-quote "<|open|>argument key=\"") text pos)
                            (< (match-beginning 0) close))
                  (let* ((key-start (match-end 0))
                         (key-end (string-match "\\\"" text key-start))
                         (arg-sep (and key-end (string-match (regexp-quote "<|sep|>") text key-end)))
                         (arg-end (and arg-sep (string-match (regexp-quote "<|close|>argument<|sep|>") text arg-sep))))
                    (if (or (null arg-end) (> arg-end close))
                        (setq pos close)
                      (let* ((key (substring text key-start key-end))
                             (value (substring text (+ arg-sep (length "<|sep|>")) arg-end))
                             (schema (nl-llm-toolcall--schema-for parser name))
                             (property (plist-get (plist-get schema :properties) (intern (concat ":" key))))
                             (type (plist-get property :type))
                             (value (if (equal type "string") value
                                      (condition-case nil (nl-llm-toolcall--json-read (string-trim value))
                                        (error (string-trim value))))))
                        (push (intern (concat ":" key)) args)
                        (push value args)
                        (setq pos (+ arg-end (length "<|close|>argument<|sep|>")))))))
                (when (or args (and (not partial) (= pos sep)))
                  (push (nl-llm-toolcall--call nil name (nreverse args)) calls)
                  (push (cons open (+ close (length "<|close|>call<|sep|>"))) spans))
                (setq at (+ close (length "<|close|>call<|sep|>")))))))
        (when (and partial (null section-end)) (push (cons section (length text)) spans))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--kimi-k3-content (text partial extract)
  "Parse Kimi K3 message TEXT into (CONTENT REASONING)."
  (when (and partial (string-prefix-p text "<|open|>message role=\"assistant\"<|sep|>"))
    (setq text ""))
  (let* ((text (replace-regexp-in-string (regexp-quote "<|open|>message role=\"assistant\"<|sep|>") "" text t t))
         (think (string-match (regexp-quote "<|open|>think<|sep|>") text))
         (response (string-match (regexp-quote "<|open|>response<|sep|>") text))
         (reasoning "") (content ""))
    (when (and partial (string-prefix-p text "<|open|>think<|sep|>"))
      (setq text ""))
    (when (and extract (null think))
      (let ((end (string-match (regexp-quote "<|close|>think<|sep|>") text)))
        (when (and end (or (null response) (< end response)))
          (setq reasoning (substring text 0 end)
                text (if response (substring text response) "")))))
    (when (and think (or (null response) (< think response)))
      (let* ((start (+ think (length "<|open|>think<|sep|>")))
             (end (or (string-match (regexp-opt '("<|close|>think<|sep|>" "<|open|>response<|sep|>")) text start)
                      (length text))))
        (when extract (setq reasoning (substring text start end)))
        (setq text (concat (substring text 0 think)
                           (if extract "" (substring text think end))
                           (substring text end)))))
    (setq response (string-match (regexp-quote "<|open|>response<|sep|>") text))
    (if response
        (let* ((start (+ response (length "<|open|>response<|sep|>")))
               (end (or (string-match (regexp-opt '("<|close|>response<|sep|>" "<|open|>tools<|sep|>" "<|close|>message<|sep|>")) text start)
                        (length text))))
          (setq content (substring text start end)))
      (unless (and think extract) (setq content text)))
    (list content reasoning)))

(defun nl-llm-toolcall--continuation-text (parser text)
  "Prefix TEXT with PARSER's saved assistant state for final-message continuation."
  (let* ((mode (nl-llm-toolcall-parser-continue-final-message parser))
         (content (or (nl-llm-toolcall-parser-continuation-content parser) ""))
         (reasoning (or (nl-llm-toolcall-parser-continuation-reasoning parser) ""))
         (continue-content (member mode '(:content content "content")))
         (continue-reasoning (member mode '(:reasoning reasoning "reasoning"))))
    (cond
     ((not (or continue-content continue-reasoning)) text)
     ((eq (nl-llm-toolcall-parser-format parser) 'gemma4)
      (concat "<|channel>thought\n" reasoning
              (if continue-content (concat "<channel|>" content) "") text))
     ((eq (nl-llm-toolcall-parser-format parser) 'functionary-v3-2)
      (if continue-content (concat "all\n" content text) text))
     ((eq (nl-llm-toolcall-parser-format parser) 'olala)
      (concat "<|im_start|>assistant<|channel_start|>analysis<|content|>" reasoning
              (if continue-content
                  (concat "<|channel_end|><|channel_start|>final<|content|>" content) "")
              text))
     ((eq (nl-llm-toolcall-parser-format parser) 'llm-jp-harmony)
      (concat "<|start|>assistant<|channel|>analysis<|message|>" reasoning
              (if continue-content
                  (concat "<|end|><|start|>assistant<|channel|>final<|message|>" content) "")
              text))
     ((eq (nl-llm-toolcall-parser-format parser) 'minimax-m3)
      (concat "<mm:think>" reasoning
              (if continue-content (concat "</mm:think>" content) "") text))
     (t text))))

(defun nl-llm-toolcall--ling3-content (text without-tools calls extract thinking)
  "Split Ling 3 TEXT after removing tools into content and reasoning."
  (let* ((clean (replace-regexp-in-string (regexp-opt '("</think>" "<|role_end|>"))
                                          "" without-tools t t))
         (end (string-match (regexp-quote "</think>") text))
         (call-at (and thinking (string-match (regexp-quote "<tool_call>") text)))
         (reasoning "") (content clean))
    (when (and extract thinking)
      (cond
       (end
        (setq reasoning (substring text 0 end)
              content (replace-regexp-in-string
                       (regexp-opt '("</think>" "<|role_end|>")) ""
                       (substring clean (min end (length clean))) t t)))
       (call-at
        (setq reasoning (substring text 0 call-at)
              content (if calls
                          (let* ((close (string-match (regexp-quote "</tool_call>") text call-at))
                                 (tail (if close (substring text (+ close (length "</tool_call>"))) ""))
                                 (tail-spans (cadr (nl-llm-toolcall--scan-tagged tail nil))))
                            (replace-regexp-in-string
                             (regexp-opt '("</think>" "<|role_end|>")) ""
                             (nl-llm-toolcall--remove-spans tail tail-spans) t t))
                        "")))
       (t (setq reasoning clean content ""))))
    (list content reasoning)))

(defun nl-llm-toolcall--tagged-arguments (body)
  "Parse JSON or parameter-tag argument BODY."
  (save-match-data
   (let ((trimmed (string-trim body)))
    (if (string-match-p "\\`[ \t\r\n]*\\(?:{\\|\\[\\)" trimmed)
        (nl-llm-toolcall--json-read trimmed)
      (let ((i 0) (result nil))
        (while (string-match "<parameter=\\([^>]+\\)>\\(\\(?:.\\|\n\\)*?\\)</parameter>" body i)
          (let ((key (intern (concat ":" (string-trim (match-string 1 body)))))
                (raw (string-trim (match-string 2 body))))
            (push key result)
            (push (nl-llm-toolcall--value raw) result)
            (setq i (match-end 0))))
        (when (null result)
          (let ((at 0))
            (while (and (string-match "<arg_key>\\(\\(?:.\\|\n\\)*?\\)</arg_key>[ \t\r\n]*<arg_value>\\(\\(?:.\\|\n\\)*?\\)</arg_value>" body at))
              (push (intern (concat ":" (string-trim (match-string 1 body)))) result)
              (push (nl-llm-toolcall--value (string-trim (match-string 2 body))) result)
              (setq at (match-end 0)))))
        (when (null result)
          (let ((at 0))
            (while (string-match "<\\([[:alpha:]_][[:alnum:]_-]*\\)>\\(\\(?:.\\|\n\\)*?\\)</\\1>" body at)
              (push (intern (concat ":" (match-string 1 body))) result)
              (push (nl-llm-toolcall--value (string-trim (match-string 2 body))) result)
              (setq at (match-end 0)))))
        (if result (nreverse result) (if (string-empty-p trimmed) nil
                            (nl-llm-toolcall--json-read trimmed))))))))

(defun nl-llm-toolcall--value (raw)
  "Interpret RAW as JSON when possible, otherwise preserve it as text."
  (if (and (> (length raw) 1)
           (= (aref raw 0) ?\")
           (= (aref raw (1- (length raw))) ?\"))
      raw
    (condition-case nil (json-parse-string raw :object-type 'plist :array-type 'list)
    (error (if (and (> (length raw) 1) (= (aref raw 0) ?')
                    (= (aref raw (1- (length raw))) ?'))
               (substring raw 1 -1) raw)))))

(defun nl-llm-toolcall--scan-dsml (text &optional partial block-name tag-space)
  "Scan DeepSeek DSML function-call blocks in TEXT."
  (ignore partial)
  (let* ((space (if tag-space " " ""))
        (block-name (or block-name "function_calls"))
        (open (concat "<｜DSML｜" space block-name ">"))
        (close-tag (concat "</｜DSML｜" space block-name ">"))
        (invoke-open (concat "<｜DSML｜" space "invoke name=\""))
        (invoke-close (concat "</｜DSML｜" space "invoke>"))
        (parameter-open-regexp (concat "<｜DSML｜" space "parameter name=\"\\([^\"]+\\)\"\\(?: string=\"\\(true\\|false\\)\"\\)?>"))
        (parameter-close (concat "</｜DSML｜" space "parameter>"))
        (cursor 0) calls spans)
    (while (string-match (regexp-quote open) text cursor)
      (let* ((start (match-beginning 0))
             (body-start (match-end 0))
             (block-end (string-match (regexp-quote close-tag) text body-start)))
        (if (null block-end)
            (setq cursor (length text))
          (let ((body (substring text body-start block-end)) (at 0))
            (while (string-match (regexp-quote invoke-open) body at)
              (let* ((name-start (match-end 0))
                     (name-end (string-match "\"[[:space:]]*>" body name-start)))
                (if (null name-end)
                    (setq at (length body))
                  (let* ((name (substring body name-start name-end))
                         (args-start (match-end 0))
                         (invoke-end (string-match (regexp-quote invoke-close)
                                                   body args-start)))
                    (if (null invoke-end)
                        (setq at (length body))
                      (let ((arguments nil) (parameter-at args-start))
                        (while (and (string-match parameter-open-regexp body parameter-at)
                                    (< (match-beginning 0) invoke-end))
                          (let* ((key (match-string 1 body))
                                 (string-p (equal (match-string 2 body) "true"))
                                 (value-start (match-end 0))
                                 (value-end (string-match
                                             (regexp-quote parameter-close)
                                             body value-start)))
                            (if (or (null value-end) (>= value-end invoke-end))
                                (setq parameter-at invoke-end)
                              (let ((raw (string-trim
                                          (substring body value-start value-end))))
                                (setq arguments
                                      (append arguments
                                              (list (intern (concat ":" key))
                                                    (if string-p raw
                                                      (nl-llm-toolcall--value raw))))
                                      parameter-at (+ value-end
                                                      (length parameter-close)))))))
                        (push (nl-llm-toolcall--call nil name arguments) calls)
                        (push (cons start (+ block-end (length close-tag))) spans))
                      (setq at (+ invoke-end (length invoke-close))))))))
            (setq cursor (+ block-end (length close-tag)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-harmony (parser text &optional partial)
  "Scan Harmony-style `to=NAME' assistant headers in TEXT using PARSER tools."
  (let ((names (nl-llm-toolcall-parser-tool-name-set parser))
        (i 0) calls spans)
    (while (string-match "<|assistant[^|]*[ \t]to=" text i)
      (let* ((start (match-beginning 0))
             (name-start (match-end 0))
             (name-boundary
              (let ((channel (string-match "<|" text name-start))
                    (close (string-match "|>" text name-start)))
                (if (and channel (or (null close) (< channel close))) channel close)))
             (header-end (and name-boundary (string-match "|>" text name-boundary))))
        (if (null header-end)
            (setq i (length text))
          (let* ((name (string-trim-right (substring text name-start name-boundary)))
                 (valid-name (if names (gethash name names)
                               (string-match-p "\\`[[:alnum:]_.-]+\\'" name)))
                 (body-start (+ header-end (length "|>")))
                 (end-match (string-match "<|\\(?:call\\|im_end\\|fim_suffix\\)|>"
                                          text body-start))
                 (body-end (or end-match (length text)))
                 (span-end (if end-match (match-end 0) body-end))
                 (body (string-trim (substring text body-start body-end))))
            (when (and valid-name (or end-match (not partial)))
              (push (nl-llm-toolcall--call nil name
                                           (if (string-empty-p body) nil
                                             (nl-llm-toolcall--json-read body)))
                    calls)
              (push (cons start span-end) spans))
            (setq i (max (1+ start) span-end))))))
    ;; GPT-OSS writes the recipient before a channel marker or inside a
    ;; channel header, then uses `<|message|>' rather than a `|>' header end.
    (let ((cursor 0))
      (while (string-match "to=functions\\." text cursor)
        (let* ((at (match-beginning 0))
               (name-start (match-end 0))
               (name-end (or (string-match "<|" text name-start) (length text)))
               (name (string-trim-right (substring text name-start name-end)))
               (valid-name (if names (gethash name names)
                             (string-match-p "\\`[[:alnum:]_.-]+\\'" name)))
               (header-end (string-match "<|message|>" text name-end))
               (body-start (and header-end (match-end 0)))
               (end-match (and body-start
                               (string-match "<|\\(?:call\\|im_end\\|fim_suffix\\|end\\)|>"
                                             text body-start)))
               (body-end (or end-match (length text)))
               (span-end (if end-match (match-end 0) body-end))
               (body (and body-start
                          (string-trim (substring text body-start body-end))))
               (context-start nil)
               (search 0))
          (while (and (< search at)
                      (string-match "<|start|>[ \t]*assistant\\|<|channel|>" text search)
                      (< (match-beginning 0) at))
            (setq context-start (match-beginning 0) search (match-end 0)))
          (unless context-start
            (setq context-start at)
            (while (and (> context-start 0)
                        (memq (aref text (1- context-start)) '(32 9 10 13)))
              (setq context-start (1- context-start))))
          (unless (cl-some (lambda (span) (and (<= (car span) at) (< at (cdr span)))) spans)
            (when (and valid-name body-start (or end-match (not partial)))
              (push (nl-llm-toolcall--call "" name
                                           (if (string-empty-p body) nil
                                             (nl-llm-toolcall--json-read body)))
                    calls)
              (push (cons context-start span-end) spans)))
          (setq cursor (max (1+ at) (or end-match header-end (length text)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--llm-jp-final-body-p (text at)
  "Return non-nil when AT is inside an LLM-jp final message body."
  (let ((cursor 0) start)
    (while (and (string-match (regexp-quote "<|start|>") text cursor)
                (< (match-beginning 0) at))
      (setq start (match-beginning 0) cursor (match-end 0)))
    (when start
      (let ((channel (string-match (regexp-quote "<|channel|>") text start))
            (message (string-match (regexp-quote "<|message|>") text start)))
        (and channel message (< channel message) (< message at)
             (string-match-p "\\`<|channel|>final\\'"
                             (substring text channel message)))))))

(defun nl-llm-toolcall--scan-llm-jp-harmony (parser text &optional partial)
  "Scan LLM-jp Harmony calls while leaving final-message bodies literal."
  (let* ((scanned (nl-llm-toolcall--scan-harmony parser text partial))
         (calls (car scanned)) (spans (cadr scanned)) kept-calls kept-spans)
    (while calls
      (let* ((call (car calls)) (span (car spans))
             (message (string-match (regexp-quote "<|message|>") text (car span)))
             (body-start (and message (+ message (length "<|message|>"))))
             (body-first (and body-start (string-match "[^ \t\r\n]" text body-start)))
             (object-root (and body-first (< body-first (length text))
                               (= (aref text body-first) ?{))))
        (unless (nl-llm-toolcall--llm-jp-final-body-p text (car span))
          (push (if object-root call (plist-put (copy-sequence call) :arguments "{"))
                kept-calls)
          (push span kept-spans)))
      (setq calls (cdr calls) spans (cdr spans)))
    (list (nreverse kept-calls) (nreverse kept-spans))))

(defun nl-llm-toolcall--llm-jp-incomplete-analysis-p (text)
  "Return non-nil when an LLM-jp analysis message has no `<|end|>'."
  (let ((cursor 0) incomplete)
    (while (and (not incomplete)
                (string-match (regexp-quote "<|channel|>analysis<|message|>")
                              text cursor))
      (let* ((message-end (match-end 0))
             (at (match-beginning 0))
             (start (let ((position 0) found)
                      (while (and (string-match (regexp-quote "<|start|>") text position)
                                  (< (match-beginning 0) at))
                        (setq found (match-beginning 0) position (match-end 0)))
                      found))
             (route (and start (string-match "to=functions\\." text start)))
             (route-in-header (and route (< route message-end)))
             (end (string-match (regexp-quote "<|end|>") text message-end)))
        (cond (route-in-header (setq cursor message-end))
              (end (setq cursor (+ end (length "<|end|>"))))
              (t (setq incomplete t)))))
    incomplete))

(defun nl-llm-toolcall--llm-jp-normalize-header-space (text)
  "Remove LLM-jp's permitted header spaces without changing message bodies."
  (let ((search 0) (cursor 0) parts)
    (while (string-match (regexp-quote "<|start|>") text search)
      (let* ((start (match-beginning 0))
             (after-start (match-end 0))
             (message (string-match (regexp-quote "<|message|>") text after-start))
             (message-end (and message (+ message (length "<|message|>"))))
             (header-end (and message-end
                              (if (and (< message-end (length text))
                                       (= (aref text message-end) ?\s))
                                  (1+ message-end)
                                message-end))))
        (if (null message)
            (let ((header (substring text start)))
              (push (substring text cursor start) parts)
              (push (replace-regexp-in-string
                     "\\(<|start|>\\|<|channel|>\\) +" "\\1" header t)
                    parts)
              (setq cursor (length text) search cursor))
          (let ((header (substring text start header-end)))
            (push (substring text cursor start) parts)
            (setq header
                  (replace-regexp-in-string
                   (regexp-quote "<|message|> ") "<|message|>"
                   (replace-regexp-in-string
                    "\\(<|start|>\\|<|channel|>\\) +" "\\1" header t)
                   t t))
            (push header parts)
            (setq cursor header-end
                  search cursor)))))
    (push (substring text cursor) parts)
    (apply #'concat (nreverse parts))))

(defun nl-llm-toolcall--llm-jp-invalid-header-p (parser text)
  "Return non-nil for malformed or undeclared LLM-jp recipient headers."
  (let ((cursor 0) invalid)
    (while (and (not invalid)
                (string-match "to=functions\\." text cursor))
      (let* ((at (match-beginning 0))
             (name-start (match-end 0))
             (start (or (let ((position 0) found)
                          (while (and (string-match (regexp-quote "<|start|>") text position)
                                      (< (match-beginning 0) at))
                            (setq found (match-beginning 0) position (match-end 0)))
                          found)
                        at))
             (previous-message (string-match (regexp-quote "<|message|>") text start))
             (channel (string-match (regexp-quote "<|channel|>") text name-start))
             (message (string-match (regexp-quote "<|message|>") text name-start))
             (known-name
              (cl-some
               (lambda (declared)
                 (and (string-prefix-p declared (substring text name-start))
                      (let ((after (+ name-start (length declared))))
                        (or (string-prefix-p "<|channel|>" (substring text after))
                            (string-prefix-p "<|message|>" (substring text after))
                            (string-prefix-p " <|constrain|>" (substring text after))))))
               (nl-llm-toolcall-parser-tool-names parser)))
             (header-p (or (null previous-message) (> previous-message at))))
        (when (and header-p
                   (or (and channel (or (null message) (< channel message))
                            (> channel name-start)
                            (memq (aref text (1- channel)) '(32 9)))
                       (and message (not known-name))))
          (setq invalid t))
        (setq cursor (max (1+ at) name-start))))
    invalid))

(defun nl-llm-toolcall--llm-jp-call-followed-by-final-p (text)
  "Return non-nil when an LLM-jp call is followed by a final message."
  (string-match-p
   "to=functions\\..*<|end|><|start|>[ \t]*assistant<|channel|>final<|message|>"
   text))

(defun nl-llm-toolcall--llm-jp-incomplete-call-p (text)
  "Return non-nil when an LLM-jp header has incomplete JSON arguments."
  (let ((cursor 0) incomplete)
    (while (and (not incomplete) (string-match "to=functions\\." text cursor))
      (let* ((at (match-beginning 0))
             (name-start (match-end 0))
             (start (or (let ((position 0) found)
                          (while (and (string-match (regexp-quote "<|start|>") text position)
                                      (< (match-beginning 0) at))
                            (setq found (match-beginning 0) position (match-end 0)))
                          found)
                        at))
             (previous-message (string-match (regexp-quote "<|message|>") text start))
             (message (string-match (regexp-quote "<|message|>") text name-start))
             (header-p (or (null previous-message) (> previous-message at)))
             (body-start (and message (+ message (length "<|message|>"))))
             (root-start (and body-start (string-match "[^ \t\r\n]" text body-start)))
             (object-start (and root-start (= (aref text root-start) ?{) root-start))
             (object-end (and object-start
                              (nl-llm-toolcall--find-end text object-start ?{ ?})))
             (raw (and object-end (substring text object-start object-end))))
        (when (and header-p message object-start
                   (or (null object-end)
                       (condition-case nil (progn (ignore (json-parse-string raw)) nil)
                         (error t))))
          (setq incomplete t))
        (setq cursor (max (1+ at) (or object-end name-start)))))
    incomplete))

(defun nl-llm-toolcall--llm-jp-dangling-end-p (text)
  "Return non-nil when a call ends without a following parallel call."
  (let ((cursor 0) invalid)
    (while (and (not invalid) (string-match "to=functions\\." text cursor))
      (let* ((at (match-beginning 0))
             (name-start (match-end 0))
             (start (or (let ((position 0) found)
                          (while (and (string-match (regexp-quote "<|start|>") text position)
                                      (< (match-beginning 0) at))
                            (setq found (match-beginning 0) position (match-end 0)))
                          found)
                        at))
             (previous-message (string-match (regexp-quote "<|message|>") text start))
             (message (string-match (regexp-quote "<|message|>") text name-start))
             (header-p (or (null previous-message) (> previous-message at))))
        (when (and header-p message)
          (let* ((body-start (+ message (length "<|message|>")))
                 (object-start (string-match "{" text body-start))
                 (object-end (and object-start
                                  (nl-llm-toolcall--find-end text object-start ?{ ?})))
                 (after (or object-end body-start)))
            (while (and (< after (length text))
                        (memq (aref text after) '(32 9 10 13)))
              (setq after (1+ after)))
            (when (and object-end
                       (string-prefix-p "<|end|>" (substring text after))
                       (not (string-prefix-p "<|start|>"
                                             (substring text (+ after (length "<|end|>")))))
                       (= (+ after (length "<|end|>")) (length text)))
              (setq invalid t))))
        (setq cursor (max (1+ at) name-start))))
    invalid))

(defun nl-llm-toolcall--harmony-xml-string-only-schema-p (schema &optional depth)
  "Whether SCHEMA's declared value types contain only strings."
  (setq depth (or depth 0))
  (when (and (listp schema) (< depth 32))
    (let* ((reference (plist-get schema :nl-llm-toolcall-ref-schema))
           (schema (or reference
                       (nl-llm-toolcall--harmony-xml-unwrapping-allof schema)))
           (type (plist-get schema :type))
           (union (nl-llm-toolcall--harmony-xml-schema-union schema))
           (enum (plist-get schema :enum)))
      (cond
       (reference
        (nl-llm-toolcall--harmony-xml-string-only-schema-p reference (1+ depth)))
       ((plist-member schema :properties) nil)
       ((plist-member schema :const) (stringp (plist-get schema :const)))
       ((plist-member schema :enum)
        (and enum (cl-every #'stringp (if (vectorp enum) (append enum nil) enum))))
       ((plist-member schema :type)
        (if (stringp type)
            (equal type "string")
          (let ((types (if (vectorp type) (append type nil) type)))
            (and types (cl-every (lambda (item) (equal item "string")) types)))))
       (union
        (let ((branches (if (vectorp union) (append union nil) union)))
          (and branches
               (cl-every (lambda (branch)
                           (nl-llm-toolcall--harmony-xml-string-only-schema-p
                            branch (1+ depth)))
                         branches))))
       (t nil)))))

(defun nl-llm-toolcall--next-delimited-tool-header
    (parser text start prefix-regexp delimiter suffix-regexp)
  "Find the next declared tool header in TEXT after START.
PREFIX-REGEXP opens a recipient, DELIMITER separates its name from the
header suffix, and SUFFIX-REGEXP must start immediately after DELIMITER."
  (let ((delimiter-regexp (regexp-quote delimiter))
        (names (nl-llm-toolcall-parser-tool-name-set parser))
        (search start) header)
    (while (and (not header) names
                (string-match prefix-regexp text search))
      (let* ((header-start (match-beginning 0))
             (name-start (match-end 0))
             (marker (string-match delimiter-regexp text name-start)))
        (if (null marker)
            (setq search (length text))
          (let ((candidate-start header-start)
                (candidate-name-start name-start)
                (probe name-start)
                (marker-end (+ marker (length delimiter))))
            (while (and (string-match prefix-regexp text probe)
                        (< (match-beginning 0) marker))
              (setq candidate-start (match-beginning 0)
                    candidate-name-start (match-end 0)
                    probe (match-end 0)))
            (let ((suffix-start (string-match suffix-regexp text marker-end)))
              (when (and suffix-start (= suffix-start marker-end))
                (let ((name (substring text candidate-name-start marker)))
                  (when (gethash name names)
                    (setq header (list candidate-start (match-end 0) name))))))
            (unless header (setq search marker-end))))))
    header))

(defun nl-llm-toolcall--harmony-xml-next-header (parser text start)
  "Find the next declared Harmony XML recipient header in TEXT after START."
  (nl-llm-toolcall--next-delimited-tool-header
   parser text start "\\(?:<|start|>assistant\\)?[ \t]*to="
   "<|channel|>analysis" "[ \t]+<|constrain|>xml<|message|>"))

(defun nl-llm-toolcall--scan-harmony-xml (parser text partial)
  "Scan Harmony XML assistant tool messages in TEXT using PARSER's tools."
  (let ((cursor 0) calls spans
        (stop-regexp "\\(?:\n</rfl:parameter>\\|<rfl:parameter name=\"\\|<|\\(?:end\\|call\\|return\\|endoftext\\|im_end\\|fim_pad\\|repo_name\\|file_sep\\)|>\\)"))
    (while (< cursor (length text))
      (let ((header (nl-llm-toolcall--harmony-xml-next-header parser text cursor)))
       (if (null header)
          (setq cursor (length text))
        (let* ((start (nth 0 header)) (body (nth 1 header))
             (name (nth 2 header))
             (eog (string-match
                   "<|\\(?:end\\|call\\|return\\|endoftext\\|im_end\\|fim_pad\\|repo_name\\|file_sep\\)|>"
                   text body))
             (eog-end (and eog (match-end 0)))
             (next (string-match "<|start|>assistant" text body))
             (bound (if eog (min eog (or next eog)) (or next (length text))))
             (calls-args nil) (at body) (complete t))
        (while (and complete
                    (string-match "<rfl:parameter name=\"\\([^\"]+\\)\">\n" text at)
                    (< (match-beginning 0) bound))
          (let* ((param-name (match-string 1 text))
                 (value-start (match-end 0))
                 (stop (string-match stop-regexp text value-start))
                 (stop-text (and stop (match-string 0 text)))
                 (stop-before-bound (and stop (< stop bound)))
                 (value-end (if stop-before-bound stop bound))
                 (closed (and stop-before-bound
                              (equal stop-text "\n</rfl:parameter>")))
                 (raw (substring text value-start value-end))
                 (clean (string-trim-right raw))
                 (tool-schema (nl-llm-toolcall--schema-for parser name))
                 (properties (and (listp tool-schema)
                                  (plist-get tool-schema :properties)))
                 (key (intern (concat ":" param-name)))
                 (known-property (and (listp properties) (plist-member properties key)))
                 (known-properties (and (listp properties) properties))
                 (parameter-schema (and known-property (plist-get properties key)))
                 (parsed
                  (cond
                   ((nl-llm-toolcall--harmony-xml-string-only-schema-p parameter-schema)
                    (cons t raw))
                   ((null known-properties)
                    (cons t (condition-case nil
                                (json-parse-string
                                 clean :object-type 'plist :array-type 'list
                                 :null-object nil :false-object :false)
                              (error clean))))
                   ((not known-property) nil)
                   (t (condition-case nil
                          (cons t (json-parse-string
                                   clean :object-type 'plist :array-type 'list
                                   :null-object nil :false-object :false))
                        (error nil))))))
            (if (or closed (not partial))
                (if parsed
                    (progn
                      (push key calls-args)
                      (push (cdr parsed) calls-args)
                      (setq at (if closed (+ stop (length "\n</rfl:parameter>")) value-end)))
                  (setq complete nil))
              (setq complete nil))))
        (when (and (or eog next (not partial))
                   (or calls-args (not partial)))
          (push (nl-llm-toolcall--call "" name (nreverse calls-args)) calls)
          (push (cons start (or eog-end bound)) spans))
          (setq cursor (max body (or next eog bound)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--harmony-xml-filter-arguments (parser call)
  "Keep the declared parameter prefix from CALL for PARSER's Harmony XML tools."
  (let* ((schema (nl-llm-toolcall--schema-for parser (plist-get call :name)))
         (properties (and (listp schema) (plist-get schema :properties))))
    (if (null properties) call
      (let ((arguments (plist-get call :arguments)) (filtered nil) (valid t))
        (while (and arguments valid)
          (let ((key (car arguments)) (value (cadr arguments)))
            (if (plist-member properties key)
                (setq filtered (cons value (cons key filtered)))
              (setq valid nil)))
          (setq arguments (cddr arguments)))
        (let ((result (copy-sequence call)))
          (plist-put result :arguments (nreverse filtered)))))))

(defun nl-llm-toolcall--python-json-text (text)
  "Normalize Python literals and quoted strings in TEXT into JSON syntax.
This follows `normalize_quotes_to_json' in llama.cpp's chat-peg-parser.cpp."
  (let ((index 0) (size (length text)) (single nil) (double nil) (parts nil))
    (while (< index size)
      (let ((char (aref text index)))
        (cond
         ((and (= char ?\\) (< (1+ index) size))
          (let ((next (aref text (1+ index))))
            (cond
             (single
              (cond ((= next ?') (push "'" parts) (setq index (1+ index)))
                    ((= next ?\") (push "\\\"" parts) (setq index (1+ index)))
                    (t (push (string char next) parts) (setq index (1+ index)))))
             (double
              (push (string char next) parts) (setq index (1+ index)))
             (t (push (string char) parts)))))
         ((and (or single double) (< char 32))
          (let ((encoded (json-serialize (string char))))
            (push (substring encoded 1 -1) parts)))
         ((= char ?\")
          (if single (push "\\\"" parts)
            (setq double (not double)) (push "\"" parts)))
         ((= char ?')
          (if double (push "'" parts)
            (setq single (not single)) (push "\"" parts)))
         ((and (not single) (not double) (memq char '(?T ?F ?N))
               (or (= index 0)
                   (not (string-match-p "[[:alnum:]_]"
                                        (string (aref text (1- index)))))))
          (let* ((end index)
                 (words '(("True" . "true") ("False" . "false")
                          ("None" . "null"))))
            (while (and (< end size)
                        (string-match-p "[[:alnum:]_]" (string (aref text end))))
              (setq end (1+ end)))
            (let* ((token (substring text index end))
                   (word (cl-find-if (lambda (pair)
                                       (string-prefix-p token (car pair))) words)))
              (if (and word (> (length token) 0))
                  (progn (push (substring (cdr word) 0 (length token)) parts)
                         (setq index (1- end)))
                (push (string char) parts)))))
         (t (push (string char) parts))))
      (setq index (1+ index)))
    (apply #'concat (nreverse parts))))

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
                            (t (condition-case nil
                                   (json-parse-string
                                    (nl-llm-toolcall--python-json-text raw))
                                 (error raw))))))
          (push key result)
          (push value result))))
    (nreverse result)))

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
          (let* ((wrapper (string-match "<|tool_call_start|>" text (max 0 (- start 64))))
                 (wrapped (and wrapper (<= wrapper start)))
                 (wrap-end (and wrapped (string-match "<|tool_call_end|>" text end))))
            (push (cons (if wrapped wrapper start)
                        (if wrap-end (match-end 0)
                          (if (and wrapped (string= (substring text end (min (length text) (1+ end))) "]"))
                              (1+ end) end))) spans))
          (setq i (if spans (max end (cdar spans)) end)))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-lfm2 (text partial)
  "Scan b13726 LFM2 bracketed Python-style tool calls in TEXT."
  (let ((open "<|tool_call_start|>")
        (close-tag "<|tool_call_end|>")
        (cursor 0) calls spans)
    (while (string-match (regexp-quote open) text cursor)
      (let* ((start (match-beginning 0))
             (body-start (match-end 0))
             (close (string-match (regexp-quote close-tag) text body-start)))
        (if (and (null close) (not partial))
            (setq cursor (length text))
          (let* ((body-end (or close (length text)))
                 (body (substring text body-start body-end))
                 (at 0)
                 (span-end (if close (+ close (length close-tag)) (length text))))
            (while (string-match "\\b\\([[:alpha:]_][[:alnum:]_.]*\\)[ \t]*(" body at)
              (let* ((name (match-string 1 body))
                     (open-paren (1- (match-end 0)))
                     (end (nl-llm-toolcall--find-end body open-paren ?\( ?\))))
                (if (null end)
                    (setq at (length body))
                  (push (nl-llm-toolcall--call
                         nil name
                         (nl-llm-toolcall--python-arguments
                          (substring body (1+ open-paren) (1- end)))) calls)
                  (push (cons start span-end) spans)
                  (setq at end))))
            (setq cursor span-end)))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-kimi-k2 (text partial)
  "Scan b13726 Kimi K2 call sections and streamed calls in TEXT."
  (let ((section-open "<|tool_calls_section_begin|>")
        (section-close "<|tool_calls_section_end|>")
        (call-open "<|tool_call_begin|>")
        (args-open "<|tool_call_argument_begin|>")
        (call-close "<|tool_call_end|>")
        (cursor 0) calls spans)
    (while (< cursor (length text))
      (let* ((section-at (string-match (regexp-quote section-open) text cursor))
             (call-at (string-match (regexp-quote call-open) text cursor))
             (section-start (and section-at (or (null call-at) (<= section-at call-at))
                                 section-at))
             (section-end (and section-start
                               (string-match (regexp-quote section-close) text
                                             (+ section-start (length section-open))))))
        (if (and (null call-at) (null section-at))
            (setq cursor (length text))
          (if (and section-start
                   (or (null call-at)
                       (and section-end (>= call-at section-end))))
              (setq cursor (if section-end (+ section-end (length section-close))
                             (length text)))
            (let* ((call-start (if (and section-start call-at (< section-start call-at))
                                   call-at
                                 (or call-at section-at)))
                   (section-start (if (and section-start call-at (< section-start call-at))
                                      section-start nil))
                   (header-start (+ call-start (length call-open)))
                   (args-start (string-match (regexp-quote args-open) text header-start))
                   (header (and args-start (substring text header-start args-start)))
                   (colon (and header (string-match ":" header)))
                   (name (and colon (string-prefix-p "functions." header)
                              (substring header (length "functions.") colon)))
                   (index (and colon (substring header (1+ colon))))
                   (valid (and name (not (string-empty-p name)) index
                               (string-match-p "\\`[0-9]+\\'" index)))
                   (json-start (and args-start
                                    (string-match "[{\\[]" text
                                                  (+ args-start (length args-open)))))
                   (json-end (and json-start
                                  (nl-llm-toolcall--find-end
                                   text json-start (aref text json-start)
                                   (if (= (aref text json-start) ?{) ?} ?\]))))
                   (next-call (string-match (regexp-quote call-open) text header-start))
                   (next-call (and next-call (if section-end
                                                 (and (< next-call section-end) next-call)
                                               next-call)))
                   (bound (or next-call section-end (length text)))
                   (call-end (and json-end
                                  (string-match (regexp-quote call-close) text json-end)))
                   (call-end (and call-end (or (null bound) (< call-end bound)) call-end))
                   (raw-end (or json-end bound (length text)))
                   (span-start (or section-start call-start))
                   (span-end (if section-end (+ section-end (length section-close))
                               (if call-end (+ call-end (length call-close)) raw-end))))
              (when (and valid json-start (or json-end partial))
                (push (nl-llm-toolcall--call
                       (concat "functions." name ":" index) name
                       (substring text json-start (or json-end raw-end))) calls)
                (push (cons span-start span-end) spans))
              (setq cursor (cond (call-end (+ call-end (length call-close)))
                                 (json-end json-end)
                                 (bound bound)
                                 (t (length text)))))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--scan-marked-json (text &optional partial)
  "Scan `[TOOL_CALLS]name[ARGS]{...}' style calls in TEXT."
  (let ((i 0) calls spans)
    (while (string-match "\\[TOOL_CALLS\\]" text i)
      (let* ((start (match-beginning 0)) (name-start (match-end 0))
             (list-start (progn
                           (while (and (< name-start (length text))
                                       (memq (aref text name-start) '(32 9 10 13)))
                             (setq name-start (1+ name-start)))
                           name-start))
             (list-end (and (< list-start (length text))
                            (= (aref text list-start) ?\[)
                            (nl-llm-toolcall--find-end text list-start ?\[ ?\])))
             (args-tag (string-match "\\[ARGS\\]" text name-start))
             (args-tag-end (and args-tag (match-end 0)))
             (next (string-match "\\[TOOL_CALLS\\]" text name-start)))
        (if list-end
            (let ((found (nl-llm-toolcall--scan-json
                          (substring text list-start list-end))))
              (dolist (call (car found))
                (push call calls)
                (push (cons start list-end) spans))
              (setq i list-end))
          (if (null args-tag) (setq i (length text))
          (let* ((header (string-trim (substring text name-start args-tag)))
                 (id (and (string-match "\\[CALL_ID\\]\\([^[]+\\)" header)
                          (string-trim (match-string 1 header))))
                 (name (string-trim (replace-regexp-in-string "\\[CALL_ID\\].*\\'" "" header)))
                 (arg-start args-tag-end)
                 (end (or (and next (string-match "\\[TOOL_CALLS\\]" text arg-start))
                          (length text)))
                 (raw (string-trim (substring text arg-start end)))
                 (valid-json (condition-case nil
                                 (progn (ignore (json-parse-string raw)) t)
                               (error nil))))
            (when (and (not (string-empty-p name))
                       (or (not partial) valid-json))
              (push (nl-llm-toolcall--call id name
                                           (if (string-empty-p raw) nil (nl-llm-toolcall--json-read raw))) calls)
              (push (cons start end) spans))
            (setq i (max (1+ start) end)))))))
    (list (nreverse calls) (nreverse spans))))

(defun nl-llm-toolcall--marked-json-complete-p (text start)
  "Return non-nil when a marked JSON call after START is complete."
  (let ((args (string-match "\\[ARGS\\]" text start)))
    (and args
         (condition-case nil
             (progn (ignore (json-parse-string (string-trim (substring text (match-end 0))))) t)
           (error nil)))))

(defun nl-llm-toolcall--functionary-name-prefix-p (text parser)
  "Return non-nil when TEXT prefixes a declared Functionary recipient."
  (let* ((set (nl-llm-toolcall-parser-tool-name-set parser))
         (names (nl-llm-toolcall-parser-tool-name-vector parser)))
    (or (and set (gethash text set))
        (let* (
             (low 0) (high (if names (length names) 0)))
          (while (< low high)
            (let ((mid (+ low (/ (- high low) 2))))
              (if (string< (aref names mid) text)
                  (setq low (1+ mid))
                (setq high mid))))
          (and names (< low (length names))
               (string-prefix-p text (aref names low)))))))

(defun nl-llm-toolcall--functionary-pending-start (text parser)
  "Return the earliest incomplete Functionary recipient prefix in TEXT."
  (let ((line-start 0) (start nil))
    (when (and (> (length text) 0) (string-prefix-p text "all\n"))
      (setq start 0))
    (let ((end (length text)) (count 0))
      (while (and (> end 0) (< count 3) (= (aref text (1- end)) ?>))
        (setq end (1- end) count (1+ count)))
      (when (> count 0)
        (setq start (if start (min start end) end))))
    (while (< line-start (length text))
      (let* ((newline (string-match "\n" text line-start))
             (line-end (or newline (length text)))
             (line (string-trim-left (substring text line-start line-end)))
             (line (if (string-prefix-p ">>>" line) (substring line 3) line))
             (candidate (and (not (string-empty-p line))
                             (nl-llm-toolcall--functionary-name-prefix-p line parser))))
        (when candidate
          (setq start (if start (min start line-start) line-start)))
        (setq line-start (if newline (1+ newline) (length text)))))
    ;; In mixed content the recipient follows >>> within a line, and parallel
    ;; calls may follow a completed JSON object without any separator.
    (let ((at 0))
      (while (string-match ">>>" text at)
        (let* ((begin (match-beginning 0))
               (body (match-end 0))
               (newline (string-match "\n" text body))
               (candidate (substring text body (or newline (length text)))))
          (when (and (not (string-empty-p candidate))
                     (nl-llm-toolcall--functionary-name-prefix-p candidate parser))
            (setq start (if start (min start begin) begin)))
          (setq at body))))
    (dolist (span (cadr (nl-llm-toolcall--scan-functionary-v3-2 text t)))
      (let* ((end (cdr span))
             (tail (substring text end))
             (tail (if (string-prefix-p ">>>" tail) (substring tail 3) tail)))
        (when (and (not (string-empty-p tail))
                   (nl-llm-toolcall--functionary-name-prefix-p tail parser))
          (setq start (if start (min start end) end)))))
    start))

(defun nl-llm-toolcall--pending-start (text format &optional parser)
  "Return the earliest open tool marker or incomplete trigger in TEXT."
  (let ((start nil)
        (open-regex (pcase format
                      ('command7 "<|START_ACTION|>")
                      ('cohere2moe "<|START_ACTION|>")
                      ('muse "\\(?:<|start|>assistant\\)? to=")
                      ;; Functionary has a parser-driven prefix scan below.
                      ;; Do not expand every declared name into a regexp here.
                      ('functionary-v3-2 "(?!)")
                      ('harmony-xml
                       "\\(?:<|start|>assistant\\)?[ \\t]*to=")
                      ('llm-jp-harmony "to=functions\\.[[:alnum:]_.-]+")
                      ('olala "<|channel_start|>tools<|content|><toolcalls>")
                      ('minimax-m3 (regexp-quote "]<]minimax[>[<tool_call>"))
                      ('cohere-markdown "Action:[ \t\r\n]*```json")
                      ('dsml "<｜DSML｜function_calls>")
                      ('lfm2 "<|tool_call_start|>")
                      ('kimi-k2 (concat (regexp-quote "<|tool_calls_section_begin|>")
                                        "\\|" (regexp-quote "<|tool_call_begin|>")))
                      ('tagged "<\\(?:tool_call>\\|function=[^>]*>\\)")
                      ('minicpm5 "<function name=\"[^\"]*\">")
                      ('gigachat-v3 "<|message_sep|>\\n\\nfunction call<|role_sep|>\\n")
                      ('apertus "<|tools_prefix|>")
                      ('deepseek-dsml "<｜DSML｜function_calls>")
                      ('deepseek-dsml-v4 "<｜DSML｜tool_calls>")
                      ('deepseek-dsml-v41 "<｜DSML｜ calls>")
                      ('gemma4 (regexp-quote "<|tool_call>"))
                      ('inkling "<|content_invoke_tool_json|>")
                      ('k2-horizon "<ifm|tool_calls>")
                      ('ling3 "<tool_call>")
                      ('harmony (concat "<|assistant[^|]*to=[^|]*\\|"
                                        "<|start|>assistant[^<]*to=functions\\.[^<]*\\|"
                                        "<|channel|>[^<]*to=functions\\.[^<]*\\|"
                                        "to=functions\\.[^<]*"))
                      ('python "\\b\\([[:alpha:]_][[:alnum:]_]*\\)[ \t]*(")
                      ('marked-json "\\[TOOL_CALLS\\]")
                      ('json "[\\[{]")
                      (_ "<\\(?:tool_call>\\|function=[^>]*>\\)\\|<|assistant[^|]*to=[^|]*|>\\|[\\[{]")))
        (i 0))
    (while (string-match open-regex text i)
      (let* ((at (match-beginning 0)) (end (match-end 0))
             (close (cond ((string-prefix-p "<tool_call>" (match-string 0 text))
                           (string-match "</tool_call>" text end))
                          ((string-prefix-p "<｜DSML｜function_calls>" (match-string 0 text))
                           (string-match "</｜DSML｜function_calls>" text end))
                          ((string-prefix-p "<|START_ACTION|>" (match-string 0 text))
                           (string-match "<|END_ACTION|>" text end))
                          ((eq format 'harmony-xml)
                           (string-match
                            "<|\\(?:call\\|return\\|endoftext\\|im_end\\|fim_pad\\|repo_name\\|file_sep\\)|>"
                            text end))
                          ((eq format 'cohere-markdown)
                           (let ((json-start (string-match "\\[" text end)))
                             (and json-start
                                  (let ((json-end (nl-llm-toolcall--find-end
                                                   text json-start ?\[ ?\])))
                                    (and json-end (string-match "```" text json-end))))))
                          ((string-prefix-p "<function=" (match-string 0 text))
                           (string-match "</function>" text end))
                          ((string-prefix-p "<function name=" (match-string 0 text))
                           (string-match "</function>" text end))
                          ((eq format 'gigachat-v3)
                           (let ((json-start (string-match "{" text end)))
                             (and json-start
                                  (nl-llm-toolcall--find-end text json-start ?{ ?}))))
                          ((eq format 'apertus)
                           (let ((json-start (string-match "\\[" text end)))
                             (and json-start
                                  (nl-llm-toolcall--find-end text json-start ?\[ ?\]))))
                          ((eq format 'gemma4)
                           (string-match (regexp-quote "<tool_call|>") text end))
                          ((eq format 'inkling)
                           (let ((json-start (string-match "{" text end)))
                             (and json-start
                                  (nl-llm-toolcall--find-end text json-start ?{ ?}))))
                          ((eq format 'k2-horizon)
                           (string-match (regexp-quote "</ifm|tool_calls>") text end))
                          ((string-prefix-p "<|assistant" (match-string 0 text))
                           (string-match "<|\\(?:call\\|im_end\\|fim_suffix\\)|>" text end))
                          ((and (eq format 'python) (= (aref (match-string 0 text)
                                                               (1- (length (match-string 0 text)))) ?\())
                           (nl-llm-toolcall--find-end text (1- end) ?\( ?\)))
                          ((eq format 'marked-json)
                           (and (string-match "\\[ARGS\\]" text end)
                                (nl-llm-toolcall--marked-json-complete-p text end)))
                          ((eq format 'lfm2)
                           (string-match "<|tool_call_end|>" text end))
                          ((eq format 'kimi-k2)
                           (if (string-prefix-p "<|tool_calls_section_begin|>"
                                                (match-string 0 text))
                               (string-match (regexp-quote "<|tool_calls_section_end|>") text end)
                             (string-match (regexp-quote "<|tool_call_end|>") text end)))
                          ((eq format 'muse)
                           (string-match (regexp-quote "</atem:function_calls>") text end))
                          (t (nl-llm-toolcall--find-end text at (aref text at)
                                                       (if (= (aref text at) ?{) ?} ?\]))))))
        (unless close
          (let ((pending-at at))
            (when (eq format 'inkling)
              (let ((search 0) header)
                (while (and (string-match (regexp-quote "<|message_model|>") text search)
                            (< (match-beginning 0) at))
                  (setq header (match-beginning 0) search (match-end 0)))
                (when header (setq pending-at header))))
            (setq start (if start (min start pending-at) pending-at))))
        (setq i (max (1+ at) end))))
    (let ((triggers (append
                     (pcase format
                       ('tagged '("<tool_call>" "<function="))
                       ('minicpm5 '("<function"))
                       ('gigachat-v3 '("assistant<|role_sep|>\n"
                                       "<|message_sep|>\n\nfunction call<|role_sep|>\n"))
                       ('apertus '("<|assistant_start|>" "<|tools_prefix|>"))
                       ('minimax-m3 '("]<]minimax[>[<tool_call>"))
                       ('muse '(" to=" "<|start|>assistant" "<|message|>"
                                "<atem:function_calls>" "<atem:invoke"))
                       ('k2-horizon '("<ifm|tool_calls>" "<ifm|tool_call>" "<ifm|arg_key>"))
                       ('inkling '("<|message_model|>" "<|content_thinking|>" "<|content_text|>"
                                      "<|content_invoke_tool_json|>" "<|end_message|>"))
                       ('kimi-k3 '("<|open|>" "<|close|>" "<|sep|>" "<|end_of_msg|>"
                                   "<|close|>think<|sep|>" "<|open|>response<|sep|>"
                                   "<|close|>response<|sep|>" "<|open|>tools<|sep|>"
                                   "<|close|>tools<|sep|>" "<|close|>message<|sep|>"))
                       ('harmony '("<|assistant to="))
                      ('harmony-xml '("<|start|>assistant to="))
                       (_ '("<tool_call>" "<function=" "<|assistant to=")))
                     '("<think>" "</think>" "<analysis>" "</analysis>"
                      "<mm:think>" "</mm:think>" "<|START_THINKING|>"
                      "<｜DSML｜function_calls>" "</｜DSML｜function_calls>"
                      "<|END_THINKING|>" "<|START_ACTION|>"
                      "Action:\n```json" "```json" "to=functions."
                      "<|channel|>analysis<|message|>"
                      "<|start|>assistant to=functions."
                      "<|channel|>analysis to=functions."
                      "[TOOL_CALLS]" "[ARGS]" "[CALL_ID]" "[THINK]" "[/THINK]"
                      "<|tool_call_start|>"
                      "<ifm|tool_calls>" "</ifm|tool_calls>" "<ifm|tool_call>"
                      "</ifm|tool_call>" "<ifm|arg_key>" "<ifm|arg_value>"
                      "</ifm|think>" "</ifm|think_fast>" "</ifm|think_faster>"
                      "<|tool_call_end|>" "<|tool_calls_section_begin|>"
                      "<|tool_call_begin|>" "<|tool_call_argument_begin|>"
                      "<|open|>" "<|close|>" "<|sep|>" "<|end_of_msg|>"
                      "<|role_end|>"
                      "<|START_TEXT|>" "<|END_TEXT|>"))))
      (dolist (trigger triggers)
        (let ((n (min (length trigger) (length text))) found)
          (while (and (> n 0) (null found))
            (when (string= (substring text (- (length text) n)) (substring trigger 0 n))
              (setq found (- (length text) n)))
            (setq n (1- n)))
          (when found (setq start (if start (min start found) found)))))
      (when (and start (memq format '(harmony llm-jp-harmony)))
        (let ((context nil) (search 0))
          (while (and (< search start)
                      (string-match "<|start|>[ \t]*assistant\\|<|channel|>" text search)
                      (< (match-beginning 0) start))
            (setq context (match-beginning 0) search (match-end 0)))
          (if context (setq start context)
            (while (and (> start 0)
                        (memq (aref text (1- start)) '(32 9 10 13)))
              (setq start (1- start))))))
      (when (and (null start) (memq format '(harmony llm-jp-harmony)) (> (length text) 0)
                 (memq (aref text (1- (length text))) '(32 9 10 13)))
        (setq start (1- (length text)))
        (while (and (> start 0)
                    (memq (aref text (1- start)) '(32 9 10 13)))
          (setq start (1- start))))
      (when (eq format 'python)
        (when (string-match "\\([[:alpha:]_][[:alnum:]_]*\\)\\'" text)
          (let ((at (match-beginning 1)))
            (setq start (if start (min start at) at)))))
      (when (and (eq format 'functionary-v3-2) parser)
        (let ((pending (nl-llm-toolcall--functionary-pending-start text parser)))
          (when pending
            (setq start (if start (min start pending) pending)))))
      (when (and (eq format 'harmony-xml) parser)
        (let ((search 0))
          (while (string-match " to=\\([[:alnum:]_.-]*\\)" text search)
            (let* ((at (match-beginning 0)) (candidate (match-string 1 text))
                   (context (or (and (string-match "<|start|>assistant" text (max 0 (- at 24)))
                                     (match-beginning 0))
                                at)))
              (when (or (string-empty-p candidate)
                        (nl-llm-toolcall--functionary-name-prefix-p candidate parser))
                (setq start (if start (min start context) context)))
              (setq search (max (1+ at) (match-end 0)))))))
      (when (eq format 'inkling)
        (let ((search 0) header content-kind)
          (while (and (string-match (regexp-quote "<|message_model|>") text search)
                      (< (match-beginning 0) (length text)))
            (setq header (match-beginning 0) search (match-end 0)))
          (when header
            (dolist (marker '("<|content_thinking|>" "<|content_text|>"
                              "<|content_invoke_tool_json|>"))
              (when (and (string-match (regexp-quote marker) text header)
                         (< (match-beginning 0) (or (string-match
                                                     (regexp-quote "<|message_model|>")
                                                     text (1+ header))
                                                    (length text))))
                (setq content-kind t)))
            (unless content-kind
              (setq start (if start (min start header) header))))))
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

(defun nl-llm-toolcall--inkling-strip-text-ends (text)
  "Remove `end_message' markers closing Inkling text blocks in TEXT."
  (let ((search 0) spans)
    (while (and (string-match (regexp-quote "<|content_text|>") text search))
      (let* ((body (match-end 0))
             (end (string-match (regexp-quote "<|end_message|>") text body)))
        (if end
            (progn (push (cons end (+ end (length "<|end_message|>"))) spans)
                   (setq search (+ end (length "<|end_message|>"))))
          (setq search (length text)))))
    (nl-llm-toolcall--remove-spans text (nreverse spans))))

(defun nl-llm-toolcall--pending-marker-prefix (text markers)
  "Return the length of TEXT's suffix that prefixes a member of MARKERS."
  (let ((limit (min (length text)
                    (apply #'max 0 (mapcar (lambda (marker) (1- (length marker))) markers))))
        (found 0))
    (while (and (> limit found) (= found 0))
      (let ((suffix (substring text (- (length text) limit))))
        (if (cl-some (lambda (marker)
                       (string-prefix-p suffix marker)) markers)
            (setq found limit)
          (setq limit (1- limit)))))
    found))

(defun nl-llm-toolcall--reasoning (text)
  "Return (CONTENT REASONING) after extracting tag and channel markers."
  (let* ((pairs '(("<|channel_start|>analysis<|content|>" "<|channel_end|>" reasoning)
                 ("<|channel_start|>final<|content|>" "<|channel_end|>" content)
                 ("<|start|>assistant to=self<|message|>" "<|eom|>" reasoning)
                 (" to=self<|message|>" "<|eom|>" reasoning)
                 ("<|start|>assistant to=commentary<|message|>" "<|eom|>" content)
                 (" to=commentary<|message|>" "<|eom|>" content)
                 ("<|start|>assistant to=user<|message|>" "<|eom|>" content)
                 (" to=user<|message|>" "<|eom|>" content)
                 ("<|channel>thought" ("<channel|>" "<|tool_call>") reasoning ("<|tool_call>") t)
                 ("<think>" ("</think>" "<｜DSML｜function_calls>" "<｜DSML｜tool_calls>"
                              "<｜DSML｜ calls>") reasoning
                 ("<｜DSML｜function_calls>" "<｜DSML｜tool_calls>" "<｜DSML｜ calls>") t)
                 ("<|inner_prefix|>" "<|inner_suffix|>" reasoning)
                 ("<|content_thinking|>" "<|end_message|>" reasoning)
                 ("[THINK]" ("[/THINK]" "[TOOL_CALLS]") reasoning ("[TOOL_CALLS]"))
                 ("<ifm|think>" ("</ifm|think>" "<ifm|tool_calls>") reasoning ("<ifm|tool_calls>") t)
                 ("<ifm|think_fast>" ("</ifm|think_fast>" "</ifm|think>" "<ifm|tool_calls>") reasoning ("<ifm|tool_calls>") t)
                 ("<ifm|think_faster>" ("</ifm|think_faster>" "</ifm|think>" "<ifm|tool_calls>") reasoning ("<ifm|tool_calls>") t)
                 ("<analysis>" "</analysis>" reasoning)
                 ("<mm:think>" "</mm:think>" reasoning)
                 ("<|START_THINKING|>" "<|END_THINKING|>" reasoning)
                 ("<|channel|>analysis<|message|>" "<|end|>" reasoning)
                 ("<|channel|>reasoning<|message|>" "<|end|>" reasoning)
                 ("<|START_TEXT|>" "<|END_TEXT|>" content)
                 ("<|channel|>final<|message|>" "<|end|>" content)))
         (start-regexp (regexp-opt (mapcar #'car pairs)))
        (cursor 0) content-parts reasoning-parts active)
    (while (< cursor (length text))
      (if active
          (let* ((end-regexp (regexp-opt (if (stringp (nth 1 active))
                                             (list (nth 1 active)) (nth 1 active))))
                 (end (string-match end-regexp text cursor))
                 (delimiter (and end (match-string 0 text))))
            (if end
                (progn
                  (if (eq (nth 2 active) 'reasoning)
                      (push (substring text cursor end) reasoning-parts)
                    (push (substring text cursor end) content-parts))
                  (let ((reasoning-p (eq (nth 2 active) 'reasoning))
                        (keep (member delimiter (nth 3 active))))
                    (setq cursor (+ end (if keep 0 (length delimiter))) active nil)
                    (when (and reasoning-p (not keep))
                      (while (and (< cursor (length text))
                                  (memq (aref text cursor) '(?\s ?\t ?\r ?\n)))
                        (setq cursor (1+ cursor))))))
              (if (eq (nth 2 active) 'reasoning)
                  (push (substring text cursor) reasoning-parts)
                (push (substring text cursor) content-parts))
              (setq cursor (length text))))
        (let ((start nil) (pair nil))
          (when (string-match start-regexp text cursor)
            (setq start (match-beginning 0)
                  pair (assoc (match-string 0 text) pairs)))
          (if (null start) (setq content-parts (cons (substring text cursor) content-parts)
                                 cursor (length text))
            (push (substring text cursor start) content-parts)
            (setq
                  cursor (+ start (length (car pair))) active pair)
            (when (nth 4 pair)
              (while (and (< cursor (length text))
                          (memq (aref text cursor) '(?\s ?\t ?\r ?\n)))
                (setq cursor (1+ cursor))))))))
    (list (mapconcat #'identity (nreverse content-parts) "")
          (mapconcat #'identity (nreverse reasoning-parts) ""))))

(defun nl-llm-toolcall-parse (parser text partial)
  "Parse TEXT using PARSER, returning :content, :reasoning and :tool-calls.
PARTIAL is non-nil while the assistant output may continue.  Incomplete tool
markers remain in content until their call can be parsed."
  (unless (nl-llm-toolcall-parser-p parser)
    (signal 'wrong-type-argument (list 'nl-llm-toolcall-parser-p parser)))
  (let* ((decoded (nl-llm-peg--normalize-utf8 text partial))
         (format (nl-llm-toolcall-parser-format parser))
         (text (let* ((raw (nl-llm-toolcall--continuation-text parser (car decoded)))
                 (raw (if (and (eq format 'translate-gemma)
                               (string-prefix-p "<start_of_turn>model\n" raw))
                          (substring raw (length "<start_of_turn>model\n")) raw))
                 (raw (if (and (eq format 'minimax-m3)
                               (string-prefix-p "</mm:think>" raw))
                          (substring raw (length "</mm:think>")) raw))
                 (raw (if (and (eq format 'cohere2moe)
                               (not (string-prefix-p "<|START_THINKING|>" raw)))
                          (concat "<|START_THINKING|>" raw) raw))
                 (raw (if (eq format 'llm-jp-harmony)
                          (nl-llm-toolcall--llm-jp-normalize-header-space raw)
                        (if (and (eq format 'functionary-v3-2)
                               (string-prefix-p "<|start_header_id|>assistant<|end_header_id|>\n\n>>>" raw))
                            (substring raw (length "<|start_header_id|>assistant<|end_header_id|>\n\n>>>")) raw)))
                 (raw (if (and (memq format '(deepseek-dsml deepseek-dsml-v4 deepseek-dsml-v41))
                                    (string-prefix-p "<｜Assistant｜>" raw))
                                (substring raw (length "<｜Assistant｜>")) raw)))
                 (cond ((and (memq format '(deepseek-dsml deepseek-dsml-v4 deepseek-dsml-v41))
                             (nl-llm-toolcall-parser-thinking-enabled parser)
                             (not (string-match-p "<think>" raw)))
                        (concat "<think>" raw))
                       ((and (eq format 'k2-horizon)
                             (not (string-match-p "<ifm|think\\(?:_fast\\|_faster\\)?\\>" raw)))
                        (concat "<ifm|think>"
                                (if (eq (nl-llm-toolcall-parser-reasoning-format parser) 'none)
                                    (concat "\n" raw)
                                  (string-trim-left raw))))
                       (t raw))))
         (llm-jp-invalid (and (eq format 'llm-jp-harmony)
                              (or (nl-llm-toolcall--llm-jp-incomplete-analysis-p text)
                                  (nl-llm-toolcall--llm-jp-incomplete-call-p text)
                                  (nl-llm-toolcall--llm-jp-invalid-header-p parser text)
                                  (nl-llm-toolcall--llm-jp-call-followed-by-final-p text)
                                  (nl-llm-toolcall--llm-jp-dangling-end-p text))))
         (stream-partial
          (and partial (not (nl-llm-toolcall-parser-continue-final-message parser))))
         (scanned (cond ((and (eq format 'minimax-m3)
                              (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                        (nl-llm-toolcall--scan-minimax-m3 parser text))
                        ((and (eq format 'muse)
                              (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                         (nl-llm-toolcall--scan-muse parser text stream-partial))
                        ((and (eq format 'olala)
                              (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                        (nl-llm-toolcall--scan-olala text))
                        ((and (eq format 'llm-jp-harmony)
                              (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                         (nl-llm-toolcall--scan-llm-jp-harmony parser text nil))
                        ((and (eq format 'functionary-v3-2)
                              (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                        (nl-llm-toolcall--scan-functionary-v3-2 text stream-partial))
                        ((and (eq format 'harmony-xml)
                              (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                         (nl-llm-toolcall--scan-harmony-xml parser text stream-partial))
                        ((and (eq format 'gemma4)
                              (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                        (nl-llm-toolcall--scan-gemma4 parser text stream-partial))
                        ((memq format '(tagged qwen3 qwen3-coder ling3))
                        (nl-llm-toolcall--scan-tagged text stream-partial))
                        ((eq format 'deepseek-dsml-v4)
                         (nl-llm-toolcall--scan-dsml text stream-partial "tool_calls"))
                        ((eq format 'deepseek-dsml-v41)
                         (nl-llm-toolcall--scan-dsml text stream-partial "calls" t))
                        ((memq format '(dsml deepseek-dsml))
                         (nl-llm-toolcall--scan-dsml text stream-partial))
                        ((memq format '(command7 cohere2moe))
                         (nl-llm-toolcall--scan-command7 text stream-partial))
                        ((eq format 'cohere-markdown)
                         (nl-llm-toolcall--scan-cohere-markdown text))
                        ((memq format '(harmony llm-jp-harmony))
                         (nl-llm-toolcall--scan-harmony parser text stream-partial))
                        ((eq format 'lfm2) (nl-llm-toolcall--scan-lfm2 text stream-partial))
                        ((eq format 'kimi-k2) (nl-llm-toolcall--scan-kimi-k2 text stream-partial))
                        ((eq format 'minicpm5) (nl-llm-toolcall--scan-minicpm5 parser text stream-partial))
                        ((eq format 'gigachat-v3) (nl-llm-toolcall--scan-gigachat-v3 text stream-partial))
                        ((eq format 'apertus) (nl-llm-toolcall--scan-apertus text stream-partial))
                        ((and (eq format 'k2-horizon) (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                         (nl-llm-toolcall--scan-k2-horizon parser text stream-partial))
                        ((and (eq format 'inkling) (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                         (nl-llm-toolcall--scan-inkling
                          text stream-partial (nl-llm-toolcall-parser-parallel-tool-calls parser)))
                        ((and (eq format 'kimi-k3) (nl-llm-toolcall-parser-tools parser)
                              (not (memq (nl-llm-toolcall-parser-tool-choice parser) '(:none none))))
                         (nl-llm-toolcall--scan-kimi-k3 parser text stream-partial))
                        ((eq format 'python) (nl-llm-toolcall--scan-python text stream-partial))
                        ((eq format 'marked-json) (nl-llm-toolcall--scan-marked-json text stream-partial))
                        (t (let ((json (nl-llm-toolcall--scan-json text))
                                 (tagged (nl-llm-toolcall--scan-tagged text stream-partial)))
                             (list (append (car json) (car tagged))
                                   (sort (append (cadr json) (cadr tagged))
                                         (lambda (a b) (< (car a) (car b)))))))))
         (scanned (if (and (eq format 'olala) (car scanned) (cadr scanned))
                      (list (car scanned)
                            (make-list (length (car scanned)) (car (cadr scanned))))
                    scanned))
         (gemma-invalid (and (eq format 'gemma4) (nth 2 scanned)))
         (text (if (and (eq format 'harmony-xml)
                        (not (nl-llm-toolcall-parser-parallel-tool-calls parser))
                        (car scanned) (cadr scanned)
                        (let ((name (plist-get (caar scanned) :name)))
                          (or (and (nl-llm-toolcall--selected-name
                                    (nl-llm-toolcall-parser-tool-choice parser))
                                   (equal name (nl-llm-toolcall--selected-name
                                                (nl-llm-toolcall-parser-tool-choice parser))))
                              (gethash name (nl-llm-toolcall-parser-tool-name-set parser)))))
                   (substring text 0 (cdr (car (cadr scanned))))
                 text))
         (tool-choice (nl-llm-toolcall-parser-tool-choice parser))
         (allowed (unless (and (eq format 'inkling)
                              (not (eq (nl-llm-toolcall-parser-tool-choice parser) 'required)))
                    (nl-llm-toolcall-parser-tool-names parser)))
         (allowed-set (nl-llm-toolcall-parser-tool-name-set parser))
         (specific-name (nl-llm-toolcall--selected-name tool-choice))
         (functionary-invalid
          (and (eq format 'functionary-v3-2)
               (or (nth 2 scanned)
                   (cl-some (lambda (call)
                              (not (if specific-name
                                       (equal specific-name (plist-get call :name))
                                     (gethash (plist-get call :name) allowed-set))))
                            (car scanned))
                   (and (not (nl-llm-toolcall-parser-parallel-tool-calls parser))
                        (> (length (car scanned)) 1)
                        (> (car (car (cadr scanned))) 0)))))
         (call-spans
          (let ((pairs (cl-loop for call in (car scanned)
                                for span in (cadr scanned) collect (cons call span))))
            (setq pairs
                  (cond ((or functionary-invalid (memq tool-choice '(:none none))) nil)
                        (specific-name
                         (cl-remove-if-not
                          (lambda (pair) (equal specific-name
                                                (plist-get (car pair) :name))) pairs))
                        (allowed
                         (cl-remove-if-not
                          (lambda (pair) (gethash (plist-get (car pair) :name) allowed-set)) pairs))
                        (t pairs)))
            (unless (or (nl-llm-toolcall-parser-parallel-tool-calls parser)
                        (and (eq format 'functionary-v3-2)
                             (or (null pairs) (= (car (cdar pairs)) 0))))
              (setq pairs (and pairs (list (car pairs)))))
            pairs))
         (calls (mapcar (lambda (call)
                          (if (eq format 'harmony-xml)
                              (nl-llm-toolcall--harmony-xml-filter-arguments parser call)
                            call))
                        (mapcar #'car call-spans)))
         (raw-spans (mapcar #'cdr call-spans))
         (raw-spans (if (eq format 'ling3)
                        (cl-loop for span in raw-spans
                                 for next in (append (cdr raw-spans) '(nil))
                                 collect (if next
                                             (let ((end (cdr span)))
                                               (while (and (< end (car next))
                                                           (memq (aref text end) '(?\s ?\t ?\r ?\n)))
                                                 (setq end (1+ end)))
                                               (cons (car span) end))
                                           span))
                      raw-spans))
         (raw-spans (if (memq format '(deepseek-dsml deepseek-dsml-v4 deepseek-dsml-v41))
                        (mapcar (lambda (span)
                                  (let ((start (car span)))
                                    (while (and (> start 0)
                                                (memq (aref text (1- start)) '(?\s ?\t ?\r ?\n)))
                                      (setq start (1- start)))
                                    (cons start (cdr span))))
                                raw-spans)
                      raw-spans))
         (pending (and stream-partial (not (memq tool-choice '(:none none)))
                       (nl-llm-toolcall--pending-start text format parser)))
         (spans (if pending
                    (sort (cons (cons pending (length text)) raw-spans)
                          (lambda (a b) (< (car a) (car b))))
                  raw-spans))
         (without-tools (nl-llm-toolcall--remove-spans text spans))
         (without-tools (if (eq format 'command7)
                            (replace-regexp-in-string
                             (regexp-opt '("<|START_RESPONSE|>" "<|END_RESPONSE|>"))
                             "" without-tools t t)
                          without-tools))
         (without-tools (if (eq format 'olala)
                            (replace-regexp-in-string
                            (regexp-opt '("<|im_start|>assistant"))
                             "" without-tools t t)
                          without-tools))
         (without-tools (if (eq format 'llm-jp-harmony)
                            (replace-regexp-in-string (regexp-quote "<|start|>assistant") ""
                                                      without-tools t t)
                          without-tools))
         (without-tools (if (and (eq format 'harmony-xml)
                                 (string-prefix-p "<|start|>assistant" without-tools))
                            (substring without-tools (length "<|start|>assistant"))
                          without-tools))
         (without-tools (if (and (eq format 'functionary-v3-2)
                                 (string-prefix-p "all\n" without-tools))
                            (substring without-tools 4) without-tools))
         (without-tools (if (eq format 'gigachat-v3)
                            (if (string-prefix-p "assistant<|role_sep|>\n" without-tools)
                                (substring without-tools (length "assistant<|role_sep|>\n"))
                              without-tools)
                          without-tools))
         (without-tools (if (and (eq format 'apertus)
                                 (string-prefix-p "<|assistant_start|>" without-tools))
                            (substring without-tools (length "<|assistant_start|>"))
                          without-tools))
         (without-tools (if (eq format 'inkling)
                            (let ((body (if (eq (nl-llm-toolcall-parser-reasoning-format parser) 'none)
                                            (nl-llm-toolcall--inkling-strip-text-ends without-tools)
                                          without-tools)))
                              (replace-regexp-in-string
                               (regexp-opt '("<|message_model|>" "<|content_text|>"))
                               "" body t t))
                          without-tools))
         (without-tools (if (and (eq format 'k2-horizon)
                                 (string-prefix-p "<|ifm|im_start|>assistant\n" without-tools))
                            (substring without-tools (length "<|ifm|im_start|>assistant\n"))
                          without-tools))
         (kimi-content (and (eq format 'kimi-k3)
                            (nl-llm-toolcall--kimi-k3-content
                             without-tools stream-partial
                             (not (eq (nl-llm-toolcall-parser-reasoning-format parser) 'none)))))
         (ling3-content (and (eq format 'ling3)
                             (nl-llm-toolcall--ling3-content
                              text without-tools calls
                              (not (eq (nl-llm-toolcall-parser-reasoning-format parser) 'none))
                              (nl-llm-toolcall-parser-thinking-enabled parser))))
         (olala-open (and stream-partial (eq format 'olala)
                          (nl-llm-toolcall--olala-open-channel-start without-tools)))
         (reasoning-markers
          (append '("<|channel>thought" "<channel|>" "<|tool_call>"
                              "<think>" "</think>" "<｜DSML｜function_calls>"
                              "<｜DSML｜tool_calls>" "<｜DSML｜ calls>"
                              "<|inner_prefix|>" "<|inner_suffix|>"
                              "<|content_thinking|>" "<|end_message|>"
                              "<mm:think>" "</mm:think>"
                              "[THINK]" "[/THINK]" "[TOOL_CALLS]"
                              "<|im_start|>assistant" "<|channel_start|>analysis"
                              "<|channel_start|>final" "<|channel_start|>tools"
                              "<|channel_start|>analysis<|content|>"
                              "<|channel_start|>final<|content|>"
                              "<|channel_start|>tools<|content|><toolcalls>"
                              "<|channel_end|>" "<|content|>" "<toolcalls>"
                              "<ifm|think>" "</ifm|think>" "<ifm|tool_calls>"
                              "<ifm|think_fast>" "</ifm|think_fast>"
                              "<ifm|think_faster>" "</ifm|think_faster>"
                              "<analysis>" "</analysis>" "<｜DSML｜analysis>"
                              "</｜DSML｜analysis>" "<｜DSML｜final>"
                              "</｜DSML｜final>" "<｜DSML｜think>"
                              "</｜DSML｜think>" "<｜DSML｜response>"
                              "</｜DSML｜response>" "<|channel|>analysis<|message|>"
                              "<|channel|>reasoning<|message|>" "<|START_TEXT|>"
                              "<|END_TEXT|>" "<|channel|>final<|message|>" "<|end|>"
                              "<|start|>assistant" " to=self<|message|>"
                              " to=user<|message|>" " to=commentary<|message|>"
                              "<|eom|>" "<atem:function_calls>" "</atem:function_calls>")
                  (when (eq format 'muse)
                    (cl-loop for name in allowed
                             append (list (concat " to=" name "<|message|>")
                                          (concat "<|start|>assistant to=" name "<|message|>"))))))
         (reasoning-text
          (if partial
              (let ((pending (nl-llm-toolcall--pending-marker-prefix without-tools reasoning-markers)))
                (substring without-tools 0 (min (or olala-open (length without-tools))
                                                (- (length without-tools) pending))))
            without-tools))
         (reason (if (eq (nl-llm-toolcall-parser-reasoning-format parser) 'none)
                     (list without-tools "")
                   (nl-llm-toolcall--reasoning reasoning-text)))
         (reason (if (and (eq format 'gemma4)
                          (not (eq (nl-llm-toolcall-parser-reasoning-format parser) 'none)))
                     (let ((content (car reason)))
                       (while (string-prefix-p "<|channel>" content)
                         (setq content (substring content (length "<|channel>"))))
                       (let ((end (string-match (regexp-quote "<channel|>") content)))
                         (list (if end (substring content 0 end) content) (cadr reason))))
                   reason))
         (reason (if kimi-content kimi-content reason))
         (reason (if ling3-content ling3-content reason))
         (reason (if (eq format 'olala)
                     (list (replace-regexp-in-string (regexp-quote "<|channel_end|>") "" (car reason) t t)
                           (replace-regexp-in-string (regexp-quote "<|channel_end|>") "" (cadr reason) t t))
                   reason))
         (reason (if (eq format 'muse)
                     (list (replace-regexp-in-string (regexp-quote "<|eom|>") ""
                                                     (car reason) t t)
                           (replace-regexp-in-string (regexp-quote "<|eom|>") ""
                                                     (cadr reason) t t))
                   reason))
         (reason (if (and (memq format '(deepseek-dsml deepseek-dsml-v4 deepseek-dsml-v41))
                          (not (nl-llm-toolcall-parser-thinking-enabled parser)))
                     (list (replace-regexp-in-string (regexp-opt '("<think>" "</think>")) ""
                                                     (car reason) t t) "")
                   reason))
         (reason (if (and (eq format 'inkling)
                          (not (eq (nl-llm-toolcall-parser-reasoning-format parser) 'none)))
                     (list (replace-regexp-in-string
                            (regexp-quote "<|end_message|>") "" (car reason) t t)
                           (cadr reason))
                   reason)))
    (ignore partial)
    (list :content (if (or functionary-invalid llm-jp-invalid gemma-invalid) "" (car reason))
          :reasoning (if (or functionary-invalid llm-jp-invalid gemma-invalid) "" (cadr reason))
          :tool-calls (if (or functionary-invalid llm-jp-invalid gemma-invalid
                              (and (eq format 'llm-jp-harmony) partial))
                          nil calls)
          :invalid-utf8 (nl-llm-peg--public-invalid-utf8 (cadr decoded)))))

(defun nl-llm-toolcall-trigger-words (parser)
  "Return trigger strings for PARSER's inferred chat format."
  (pcase (nl-llm-toolcall-parser-format parser)
    ('harmony '("<|assistant to=" "<|start|>assistant to=" "to=functions."
                "<|channel|>" "<|message|>" "<|call|>"))
    ('llm-jp-harmony '("<|start|>" "<|channel|>" "to=functions." "<|message|>" "<|end|>"))
    ('qwen3 '("<tool_call>"))
    ('qwen3-coder '("<tool_call>" "<function=" "<parameter="))
    ('command7 '("<|START_ACTION|>" "<|START_THINKING|>" "<|START_RESPONSE|>"))
    ('cohere2moe '("<|START_THINKING|>" "<|START_TEXT|>" "<|START_ACTION|>"))
    ('muse '("<|start|>assistant" "<|message|>" "<|eom|>" "<atem:function_calls>"
             "<atem:invoke" "<atem:parameter"))
    ('functionary-v3-2 '(">>>all" ">>>"))
                      ('harmony-xml '("<|start|>assistant" " to=" "<|constrain|>xml"
                                      "<|start|>assistant to="
                    "<rfl:parameter name=" "<|channel|>analysis<|message|>"
                    "<|channel|>final<|message|>"))
    ('olala '("<|channel_start|>analysis" "<|channel_start|>final"
              "<|channel_start|>tools" "<toolcalls>" "<call id=" "<arguments>"))
    ('minimax-m3 '("]<]minimax[>[<tool_call>" "]<]minimax[>[<invoke name=" "<mm:think>" "</mm:think>"))
    ('cohere-markdown '("Action:" "```json"))
    ('dsml '("<｜DSML｜function_calls>" "<｜DSML｜invoke" "<｜DSML｜parameter"))
    ('deepseek-dsml '("<｜DSML｜function_calls>" "<｜DSML｜invoke" "<｜DSML｜parameter"))
    ('deepseek-dsml-v4 '("<｜DSML｜tool_calls>" "<｜DSML｜invoke" "<｜DSML｜parameter"))
    ('deepseek-dsml-v41 '("<｜DSML｜ calls>" "<｜DSML｜ invoke" "<｜DSML｜ parameter"))
    ('gemma4 '("<|channel>thought" "<channel|>" "<|tool_call>" "<tool_call|>"))
    ('lfm2 '("<|tool_call_start|>" "<|tool_call_end|>"))
    ('kimi-k2 '("<|tool_call_begin|>"))
    ('minicpm5 '("<function" "<param"))
    ('gigachat-v3 '("<|message_sep|>\n\nfunction call<|role_sep|>\n"))
    ('apertus '("<|tools_prefix|>" "<|tools_suffix|>" "<|inner_prefix|>"))
    ('k2-horizon '("<ifm|tool_calls>" "<ifm|tool_call>"))
    ('inkling '("<|content_invoke_tool_json|>" "<|end_message|>"))
    ('kimi-k3 '("<|open|>tools<|sep|>" "<|open|>call tool=\"" "<|open|>argument key=\""))
    ('ling3 '("<tool_call>" "<arg_key>" "<arg_value>" "</think>" "<|role_end|>"))
    ('tagged '("<tool_call>" "<function="))
    ('python '("("))
    ('json '("{\"name\"" "{\"tool_calls\""))
    ('marked-json '("[TOOL_CALLS]" "[ARGS]"))
    ('generic '("{\"name\"" "{\"tool_calls\""))
    (_ nil)))

(defun nl-llm-toolcall--grammar-names (parser)
  "Return the declared names the generated grammar should accept."
  (let ((selected (nl-llm-toolcall--selected-name
                   (nl-llm-toolcall-parser-tool-choice parser))))
    (or (and selected (list selected))
        (delq nil (mapcar #'nl-llm-toolcall--declared-name
                          (nl-llm-toolcall-parser-tools parser)))
        '("TOOL"))))

(defun nl-llm-toolcall--grammar-parameter-names (parser)
  "Return declared parameter names for PARSER's selected tools."
  (let* ((selected (nl-llm-toolcall--selected-name
                    (nl-llm-toolcall-parser-tool-choice parser)))
         (names
          (cl-loop for tool in (nl-llm-toolcall-parser-tools parser)
                   when (or (null selected)
                            (equal selected (nl-llm-toolcall--declared-name tool)))
                   append (let* ((function (plist-get tool :function))
                                 (schema (and (listp function)
                                              (plist-get function :parameters)))
                                 (properties (and (listp schema)
                                                  (plist-get schema :properties))))
                            (cl-loop for (key _) on properties by #'cddr
                                     collect (substring (symbol-name key) 1))))))
    (or (delete-dups names) '("ARG"))))

(defun nl-llm-toolcall--harmony-xml-simple-pattern-alternation-rule (pattern name quote)
  "Compile one anchored grouped alternation of simple PATTERN branches."
  (let* ((prefix (cond ((and (stringp pattern) (string-prefix-p "^(?:" pattern)) "^(?:")
                       ((and (stringp pattern) (string-prefix-p "^(" pattern)) "^(")))
         (suffix ")$"))
    (when (and prefix (string-suffix-p suffix pattern)
               (string-suffix-p suffix pattern))
      (let* ((body (substring pattern (length prefix) (- (length pattern) (length suffix))))
             (branches (split-string body "|" nil)))
        (when (and (> (length branches) 1) (= (cl-count ?| body) (1- (length branches))))
          (let (expressions valid)
            (setq valid t)
            (cl-loop for branch in branches for index from 0 while valid do
                     (let* ((branch-name (format "%s-alt-%d" name index))
                            (branch-rule
                             (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                              (concat "^" branch "$") branch-name quote))
                            (line (and branch-rule
                                       (car (split-string branch-rule "\n" t))))
                            (prefix-position
                             (and line
                                  (string-match
                                   (regexp-quote
                                    (concat " ::= " (funcall quote "\"") " ("))
                                   line)))
                            (suffix-position
                             (and prefix-position
                                  (string-match
                                   (regexp-quote (concat ") " (funcall quote "\"")))
                                   line (match-end 0)))))
                       (if (or (null suffix-position)
                               (and branch-rule
                                    (> (length (split-string branch-rule "\n" t)) 1)))
                           (setq valid nil)
                         (push (substring line
                                          (+ prefix-position
                                             (length (concat " ::= "
                                                             (funcall quote "\"") " (")))
                                          suffix-position)
                               expressions))))
            (when valid
              (concat name " ::= " (funcall quote "\"") " (("
                      (mapconcat #'identity (nreverse expressions) " | ") ")) "
                      (funcall quote "\"") "\n"))))))))

(defun nl-llm-toolcall--harmony-xml-pattern-alternation-dot-star-rule (pattern name quote)
  "Compile an anchored alternation followed by a wildcard repetition."
  (when (and (stringp pattern)
             (or (string-prefix-p "^(?:" pattern) (string-prefix-p "^(" pattern))
             (or (string-suffix-p ").*$" pattern)
                 (string-suffix-p ")+$" pattern)
                 (string-suffix-p ")*$" pattern)
                 (string-suffix-p ")?$" pattern)))
    (let* ((group-prefix (if (string-prefix-p "^(?:" pattern) "^(?:" "^("))
           (dot-star (string-suffix-p ").*$" pattern))
           (tail (if dot-star "dot*"
                   (substring pattern (- (length pattern) 2) (1- (length pattern)))))
           (body (substring pattern (length group-prefix)
                            (- (length pattern) (if dot-star 4 3))))
           (group-rule
            (nl-llm-toolcall--harmony-xml-simple-pattern-alternation-rule
             (concat group-prefix body ")$") (concat name "-alternation") quote))
           (line (and group-rule (car (split-string group-rule "\n" t))))
           (expression-prefix (concat " ::= " (funcall quote "\"") " ("))
           (expression-start (and line (string-match (regexp-quote expression-prefix) line)))
           (expression-suffix (concat ") " (funcall quote "\"")))
           (expression-end (and expression-start
                                (string-match (regexp-quote expression-suffix) line
                                              (+ expression-start (length expression-prefix))))))
      (when expression-end
        (concat name " ::= " (funcall quote "\"") " ("
                (substring line (+ expression-start (length expression-prefix)) expression-end)
                (if dot-star " dot*" tail) ") " (funcall quote "\"") "\n"
                (if dot-star "dot ::= [^\\x0A\\x0D]\n" ""))))))

(defun nl-llm-toolcall--harmony-xml-pattern-escape (pattern position limit)
  "Return the consumed size and GBNF spelling for an escape at POSITION."
  (when (and (< (1+ position) limit) (eq (aref pattern position) ?\\))
    (let ((kind (aref pattern (1+ position))))
      (cond
       ((memq kind '(?^ ?$ ?. ?\[ ?\] ?\( ?\) ?| ?{ ?} ?* ?+ ??))
        (list 2 (char-to-string kind)))
       ((memq kind '(?t ?r ?n ?\\ ?\" ?\[ ?\] ?-))
        (list 2 (substring pattern position (+ position 2))))
       ((memq kind '(?x ?u ?U))
        (let* ((digits (cdr (assq kind '((?x . 2) (?u . 4) (?U . 8)))))
               (end (+ position 2 digits)))
          (when (and (<= end limit)
                     (cl-loop for index from (+ position 2) below end
                              always (memq (aref pattern index)
                                           '(?0 ?1 ?2 ?3 ?4 ?5 ?6 ?7 ?8 ?9
                                             ?a ?b ?c ?d ?e ?f
                                             ?A ?B ?C ?D ?E ?F))))
            (list (+ 2 digits) (substring pattern position end)))))))))

(defun nl-llm-toolcall--harmony-xml-escaped-pattern-rule (pattern name quote)
  "Compile PATTERN when it uses escaped regex punctuation as literal text."
  (when (and (stringp pattern) (> (length pattern) 2)
             (eq (aref pattern 0) ?^) (eq (aref pattern (1- (length pattern))) ?$))
    (let ((position 1) (limit (1- (length pattern))) (class nil) (escaped nil)
          (sentinel ?~) (mappings nil) (pieces nil) (valid t))
      (while (and (< position limit) valid)
        (let ((char (aref pattern position)))
          (cond
           (escaped (push (char-to-string char) pieces) (setq escaped nil))
           ((eq char ?\\)
            (if class
                (progn (push (char-to-string char) pieces) (setq escaped t))
              (let ((escape (nl-llm-toolcall--harmony-xml-pattern-escape
                             pattern position limit)))
              (if escape
                  (progn
                    (while (and (> sentinel ? )
                                (or (assq sentinel mappings)
                                    (memq sentinel '(?\\ ?\" ?\[ ?\] ?{ ?} ?\( ?\) ?| ?. ?^ ?$ ?* ?+ ??))
                                    (string-match-p (regexp-quote (char-to-string sentinel)) pattern)
                                    (string-match-p (regexp-quote (char-to-string sentinel)) name)))
                      (setq sentinel (1- sentinel)))
                    (if (<= sentinel ? )
                        (setq valid nil)
                      (push (cons sentinel (cadr escape)) mappings)
                      (push (char-to-string sentinel) pieces)
                      (setq sentinel (1- sentinel)
                            position (+ position (1- (car escape))))))
                (setq valid nil)))))
           ((eq char ?\[) (setq class t) (push "[" pieces))
           ((and class (eq char ?\])) (setq class nil) (push "]" pieces))
           (t (push (char-to-string char) pieces))))
        (setq position (1+ position)))
      (when (and valid mappings)
        (let ((result
               (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                (concat "^" (apply #'concat (nreverse pieces)) "$") name quote)))
          (when result
            (dolist (mapping mappings result)
              (setq result
                    (concat
                     (mapconcat
                      (lambda (line)
                        (let ((rule-start (string-match " ::= " line)))
                          (if rule-start
                              (concat (substring line 0 (+ rule-start 5))
                                      (replace-regexp-in-string
                                       (regexp-quote (char-to-string (car mapping)))
                                       (cdr mapping)
                                       (substring line (+ rule-start 5)) t t))
                            line)))
                      (split-string result "\n" t) "\n")
                     "\n")))))))))

(defun nl-llm-toolcall--harmony-xml-pattern-class-end (pattern start limit)
  "Return the end of a GBNF-compatible character class in PATTERN."
  (let ((position (1+ start)) (closed nil) (valid t))
    (while (and (< position limit) (not closed) valid)
      (let ((char (aref pattern position)))
        (cond
         ((eq char ?\\)
          (let* ((kind (and (< (1+ position) limit) (aref pattern (1+ position))))
                 (size
                  (cond
                   ((memq kind '(?t ?r ?n ?\\ ?\" ?\[ ?\] ?-)) 2)
                   ((memq kind '(?x ?u ?U))
                    (let* ((digits (cdr (assq kind '((?x . 2) (?u . 4) (?U . 8)))))
                           (end (+ position 2 digits)))
                      (when (and (<= end limit)
                                 (cl-loop for index from (+ position 2) below end
                                          always (memq (aref pattern index)
                                                       '(?0 ?1 ?2 ?3 ?4 ?5 ?6 ?7 ?8 ?9
                                                         ?a ?b ?c ?d ?e ?f
                                                         ?A ?B ?C ?D ?E ?F))))
                        (+ 2 digits)))))))
            (if size (setq position (+ position size))
              (setq valid nil))))
         ((eq char ?\]) (setq closed t))
         (t (setq position (1+ position))))))
    (and valid closed position)))

(defun nl-llm-toolcall--harmony-xml-pattern-group-bounds (pattern)
  "Return the first balanced parenthesized group bounds in PATTERN."
  (let ((position 0) (start nil) (depth 0) (class nil) (escaped nil) (end nil))
    (while (and (< position (length pattern)) (null end))
      (let ((char (aref pattern position)))
        (cond
         (escaped (setq escaped nil))
         ((eq char ?\\) (setq escaped t))
         ((eq char ?\[) (setq class t))
         ((and class (eq char ?\])) (setq class nil))
         ((not class)
          (cond ((eq char ?\()
                 (unless start (setq start position))
                 (setq depth (1+ depth)))
                ((and start (eq char ?\)))
                 (setq depth (1- depth))
                 (when (= depth 0) (setq end position))))))
        (setq position (1+ position))))
    (and start end (cons start end))))

(defun nl-llm-toolcall--harmony-xml-pattern-split-alternatives (pattern)
  "Split PATTERN on unescaped top-level regex alternatives."
  (let ((position 0) (start 0) (depth 0) (class nil) (escaped nil) (parts nil))
    (while (< position (length pattern))
      (let ((char (aref pattern position)))
        (cond
         (escaped (setq escaped nil))
         ((eq char ?\\) (setq escaped t))
         ((eq char ?\[) (setq class t))
         ((and class (eq char ?\])) (setq class nil))
         ((not class)
          (cond ((eq char ?\() (setq depth (1+ depth)))
                ((eq char ?\)) (setq depth (1- depth)))
                ((and (= depth 0) (eq char ?|))
                 (push (substring pattern start position) parts)
                 (setq start (1+ position))))))
        (setq position (1+ position))))
    (nreverse (cons (substring pattern start) parts))))

(defun nl-llm-toolcall--harmony-xml-pattern-rule-expression (rule quote)
  "Extract the expression and helper definitions from one generated RULE."
  (when rule
    (let* ((lines (split-string rule "\n" t))
           (line (car lines))
           (prefix (concat " ::= " (funcall quote "\"") " ("))
           (suffix (concat ") " (funcall quote "\"")))
           (start (and line (string-match (regexp-quote prefix) line)))
           (end (and start (string-match (regexp-quote suffix) line
                                         (+ start (length prefix))))))
      (when end
        (cons (substring line (+ start (length prefix)) end)
              (if (cdr lines) (concat (mapconcat #'identity (cdr lines) "\n") "\n") ""))))))

(defun nl-llm-toolcall--harmony-xml-pattern-bounds (suffix)
  "Parse a numeric bounded-repeat SUFFIX, returning end, minimum, and maximum."
  (when (string-prefix-p "{" suffix)
    (let ((end (string-match "}" suffix)))
      (when end
        (let* ((parts (split-string (substring suffix 1 end) "," nil))
               (valid (and (<= 1 (length parts) 2)
                           (or (= (length parts) 2)
                               (not (string-empty-p (car parts))))
                           (cl-every (lambda (part)
                                       (or (string-empty-p part)
                                           (string-match-p "\\`[0-9]+\\'" part)))
                                     parts))))
          (when valid
            (let* ((minimum (if (string-empty-p (car parts)) 0
                              (string-to-number (car parts))))
                   (maximum (cond ((= (length parts) 1) minimum)
                                  ((string-empty-p (cadr parts)) nil)
                                  (t (string-to-number (cadr parts))))))
              (when (and maximum (< maximum minimum)) (setq maximum minimum))
              (list (1+ end) minimum maximum))))))))

(defun nl-llm-toolcall--harmony-xml-pattern-repeat-text (minimum maximum)
  "Return b13726's GBNF repetition suffix for MINIMUM and MAXIMUM."
  (cond ((equal maximum 0) "")
        ((and (= minimum 0) (equal maximum 1)) "?")
        ((and (= minimum 1) (null maximum)) "+")
        ((and (= minimum 0) (null maximum)) "*")
        (t (format "{%d,%s}" minimum (if maximum (number-to-string maximum) "")))))

(defun nl-llm-toolcall--harmony-xml-pattern-fragment (pattern name quote depth state)
  "Compile unanchored PATTERN to an expression and helper rules using STATE."
  (when (and (<= depth 128) (stringp pattern))
    (let ((bounds (nl-llm-toolcall--harmony-xml-pattern-group-bounds pattern)))
      (if (null bounds)
          (nl-llm-toolcall--harmony-xml-pattern-rule-expression
           (nl-llm-toolcall--harmony-xml-simple-pattern-rule
            (concat "^" pattern "$") name quote) quote)
        (let* ((open (car bounds)) (close (cdr bounds))
               (prefix (substring pattern 0 open))
               (group-open-end (if (and (< (+ open 2) (length pattern))
                                        (string= (substring pattern open (+ open 3)) "(?:"))
                                   (+ open 3) (1+ open)))
               (inner (substring pattern group-open-end close))
               (suffix (substring pattern (1+ close)))
               (quantifier (and (not (string-empty-p suffix))
                                (memq (aref suffix 0) '(?* ?+ ??))
                                (char-to-string (aref suffix 0))))
               (repeat-bounds (and (null quantifier)
                                   (nl-llm-toolcall--harmony-xml-pattern-bounds suffix)))
               (tail (cond (quantifier (substring suffix 1))
                           (repeat-bounds (substring suffix (car repeat-bounds)))
                           (t suffix)))
               (prefix-part (and (not (string-empty-p prefix))
                                 (nl-llm-toolcall--harmony-xml-pattern-fragment
                                  prefix (concat name "-prefix") quote (1+ depth) state)))
               (branches (nl-llm-toolcall--harmony-xml-pattern-split-alternatives inner))
               (branch-parts
                (cl-loop for branch in branches for index from 0
                         collect (nl-llm-toolcall--harmony-xml-pattern-fragment
                                  branch (format "%s-alt-%d" name index) quote (1+ depth) state)))
               (repeat-expression (and repeat-bounds
                                       (concat "("
                                               (mapconcat #'car branch-parts " | ") ")")))
               (repeat-entry (and repeat-expression
                                  (assoc repeat-expression (aref state 2))))
               (repeat-id
                (and repeat-expression
                     (or (cdr repeat-entry)
                         (let ((id (format "%s-%d" (aref state 0) (aref state 1))))
                           (aset state 1 (1+ (aref state 1)))
                           (aset state 2 (cons (cons repeat-expression id) (aref state 2)))
                           id))))
               (repeat-definition (and repeat-id (not repeat-entry)
                                       (format "%s ::= %s\n" repeat-id repeat-expression)))
               (tail-part (and (not (string-empty-p tail))
                               (nl-llm-toolcall--harmony-xml-pattern-fragment
                                tail (concat name "-tail") quote (1+ depth) state))))
          (when (and (or (string-prefix-p "(?:" (substring pattern open))
                         (and (eq (aref pattern open) ?\()
                              (or (= (+ open 1) (length pattern))
                                  (not (eq (aref pattern (1+ open)) ??)))))
                     (cl-every #'identity branch-parts)
                     (or (string-empty-p prefix) prefix-part)
                     (or (string-empty-p tail) tail-part))
            (cons
             (mapconcat #'identity
                        (delq nil
                              (list (and prefix-part (car prefix-part))
                                    (if repeat-bounds
                                        (if (equal (nth 2 repeat-bounds) 0) ""
                                          (concat repeat-id
                                                  (nl-llm-toolcall--harmony-xml-pattern-repeat-text
                                                   (cadr repeat-bounds) (nth 2 repeat-bounds))))
                                      (concat "("
                                              (mapconcat #'car branch-parts " | ") ")"
                                              (or quantifier "")))
                                    (and tail-part (car tail-part))))
                        " ")
             (concat (or repeat-definition "")
                     (or (and prefix-part (cdr prefix-part)) "")
                     (mapconcat #'cdr branch-parts "")
                     (or (and tail-part (cdr tail-part)) "")))))))))

(defun nl-llm-toolcall--harmony-xml-nested-pattern-rule (pattern name quote)
  "Compile anchored PATTERN with nested noncapturing groups and alternatives."
  (when (and (stringp pattern) (> (length pattern) 2)
             (eq (aref pattern 0) ?^) (eq (aref pattern (1- (length pattern))) ?$)
             (nl-llm-toolcall--harmony-xml-pattern-group-bounds
              (substring pattern 1 -1)))
    (let* ((compiled
            (nl-llm-toolcall--harmony-xml-pattern-fragment
             (substring pattern 1 -1) name quote 0 (vector name 1 nil)))
           (rules (and compiled
                       (delete-dups (split-string (cdr compiled) "\n" t)))))
      (when compiled
        (concat name " ::= " (funcall quote "\"") " ("
                (car compiled) ") " (funcall quote "\"") "\n"
                (if rules (concat (mapconcat #'identity rules "\n") "\n") ""))))))

(defun nl-llm-toolcall--harmony-xml-simple-pattern-rule (pattern name quote)
  "Compile anchored PATTERN made of literals, classes, dots, and repeats.
Return the grammar rules under NAME, falling back to a string rule."
  (save-match-data
    (or (nl-llm-toolcall--harmony-xml-escaped-pattern-rule pattern name quote)
        (nl-llm-toolcall--harmony-xml-pattern-alternation-dot-star-rule pattern name quote)
        (nl-llm-toolcall--harmony-xml-simple-pattern-alternation-rule pattern name quote)
        (nl-llm-toolcall--harmony-xml-nested-pattern-rule pattern name quote)
        (when (and (stringp pattern) (> (length pattern) 2)
             (eq (aref pattern 0) ?^)
             (eq (aref pattern (1- (length pattern))) ?$))
    (let ((cursor 1) (limit (1- (length pattern))) (index 0)
          (sub-index 0) (valid t) pieces rules sub-rules)
      (while (and valid (< cursor limit))
        (let* ((character (aref pattern cursor))
               (class-end (and (eq character ?\[)
                               (nl-llm-toolcall--harmony-xml-pattern-class-end
                                pattern cursor limit)))
               (class-valid (and class-end (< class-end limit)))
               (dot (eq character ?.))
               (atom-end (if class-valid
                             (1+ class-end)
                           (if dot
                               (1+ cursor)
                           (let ((end cursor) (stopped nil))
                             (while (and (< end limit) (not stopped)
                                         (not (memq (aref pattern end)
                                                    '(?\\ ?\[ ?\] ?{ ?} ?\( ?\) ?| ?. ?^ ?$ ?* ?+ ?\?))))
                               (if (or (= end cursor) (= end (1- limit))
                                       (eq (aref pattern (1+ end)) ?.)
                                       (not (memq (aref pattern (1+ end))
                                                  '(?* ?+ ?\? ?{ ?} ?\( ?\) ?| ?^ ?$))))
                                   (setq end (1+ end))
                                 (setq stopped t)))
                             end))))
               (atom (cond (class-valid (substring pattern cursor atom-end))
                           (dot "dot")
                           ((and (> atom-end cursor) (not (eq character ?\[)))
                            (funcall quote (substring pattern cursor atom-end)))))
               (literal-atom (and (not class-valid) (not dot)))
               (next atom-end)
               (quantifier "")
               (bounded nil))
          (if (null atom)
              (setq valid nil)
            (cond
                 ((and (< next limit) (memq (aref pattern next) '(?* ?+ ?\?)))
                  (setq quantifier (char-to-string (aref pattern next))
                        next (1+ next)))
                 ((and (< next limit) (eq (aref pattern next) ?{))
                  (setq bounded t)
                  (let ((quantifier-end (string-match "}" pattern next)))
                    (if (or (null quantifier-end) (>= quantifier-end limit))
                        (setq valid nil)
                      (let* ((bounds (substring pattern (1+ next) quantifier-end))
                             (parts (split-string bounds "," nil))
                             (valid-parts
                              (and (<= 1 (length parts) 2)
                                   (cl-every (lambda (part)
                                               (or (string-empty-p part)
                                                   (string-match-p "\\`[0-9]+\\'" part)))
                                             parts))))
                        (if (not valid-parts)
                            (setq valid nil)
                          (let* ((minimum (string-to-number (car parts)))
                                 (maximum (if (= (length parts) 1)
                                              minimum
                                            (and (not (string-empty-p (cadr parts)))
                                                 (string-to-number (cadr parts)))))
                                 (maximum (if (and maximum (< maximum minimum))
                                              minimum maximum)))
                            (if (and maximum (= maximum 0))
                                (setq valid nil)
                              (setq quantifier
                                    (cond ((and (= minimum 0) (equal maximum 1)) "?")
                                          ((and (= minimum 1) (null maximum)) "+")
                                          ((and (= minimum 0) (null maximum)) "*")
                                          (t (format "{%d,%s}" minimum
                                                     (if maximum
                                                         (number-to-string maximum) ""))))
                                    next (1+ quantifier-end))))))))))
                (cond ((string-empty-p quantifier) (push atom pieces))
                      (bounded
                       (if literal-atom
                           (push (concat atom quantifier) pieces)
                         (let* ((existing (assoc atom sub-rules))
                                (rule-name (or (cdr existing)
                                               (format "%s-%d" name (1+ sub-index)))))
                           (unless existing
                             (setq sub-index (1+ sub-index))
                             (push (cons atom rule-name) sub-rules)
                             (push (format "%s ::= %s\n" rule-name atom) rules))
                           (push (concat rule-name quantifier) pieces))))
                      (t (push (concat atom quantifier) pieces)))
            (when (and dot (not (member "dot ::= [^\\x0A\\x0D]\n" rules)))
              (push "dot ::= [^\\x0A\\x0D]\n" rules))
            (setq index (1+ index) cursor next))))
      (when (and valid (= cursor limit) (> index 0))
        (concat name " ::= " (funcall quote "\"") " ("
                (mapconcat #'identity (nreverse pieces) " ") ") "
                (funcall quote "\"") "\n"
                (apply #'concat (nreverse rules))))))
        (when (stringp pattern) (format "%s ::= string\n" name)))))

(defun nl-llm-toolcall--harmony-xml-schema-union (schema)
  "Return SCHEMA's anyOf, oneOf, or expanded type-array alternatives."
  (if (and (not (plist-member schema :properties))
           (or (plist-member schema :oneOf) (plist-member schema :anyOf)))
      (if (plist-member schema :oneOf)
          (plist-get schema :oneOf)
        (plist-get schema :anyOf))
    (let ((type (plist-get schema :type)))
      (when (and (plist-member schema :type)
                 (not (stringp type))
                 (or (listp type) (vectorp type)))
        (mapcar (lambda (item)
                  (let ((branch (copy-sequence schema)))
                    (setq branch (plist-put branch :type item)
                          branch (plist-put branch :oneOf nil)
                          branch (plist-put branch :anyOf nil))
                    branch))
                (append type nil))))))

(defun nl-llm-toolcall--harmony-xml-integer-schema-bounds (schema)
  "Fold integer SCHEMA exclusive bounds into inclusive b13726 bounds."
  (if (not (and (listp schema) (equal (plist-get schema :type) "integer")))
      schema
    (let ((result (copy-sequence schema)))
      (when (or (plist-member schema :minimum)
                (plist-member schema :exclusiveMinimum))
        (let* ((minimum (if (plist-member schema :minimum)
                            (plist-get schema :minimum)
                          (1+ (floor (plist-get schema :exclusiveMinimum)))))
               (minimum (if (and (plist-member schema :minimum) (numberp minimum))
                            (ceiling minimum) minimum)))
          (setq result (plist-put result :minimum minimum))))
      (when (or (plist-member schema :maximum)
                (plist-member schema :exclusiveMaximum))
        (let* ((maximum (if (plist-member schema :maximum)
                            (plist-get schema :maximum)
                          (1- (ceiling (plist-get schema :exclusiveMaximum)))))
               (maximum (if (and (plist-member schema :maximum) (numberp maximum))
                            (floor maximum) maximum)))
          (setq result (plist-put result :maximum maximum))))
      result)))

(defun nl-llm-toolcall--harmony-xml-schema-count (schema key default &optional path)
  "Read non-negative JSON Schema count KEY from SCHEMA like b13726."
  (if (not (plist-member schema key))
      default
    (let* ((raw (plist-get schema key))
           (value (and (integerp raw) (nl-llm-peg--grammar-schema-int32 raw))))
      (unless (and value (>= value 0))
        (error "JSON schema error at %s: %s must be a non-negative integer"
               (or path "#")
               (substring (symbol-name key) 1)))
      value)))

(defun nl-llm-toolcall--harmony-xml-validate-string-schema (schema path)
  "Validate string-specific keyword types in SCHEMA as b13726 does at PATH."
  (let* ((type (plist-get schema :type))
         (alternative-key (cond ((plist-member schema :oneOf) :oneOf)
                                ((plist-member schema :anyOf) :anyOf)))
         (alternatives (and alternative-key (plist-get schema alternative-key))))
    (cond
     ((and alternative-key (not (plist-member schema :properties)))
      (cl-loop for branch in (if (vectorp alternatives)
                                 (append alternatives nil) alternatives)
               for index from 0 do
               (nl-llm-toolcall--harmony-xml-validate-string-schema
                branch (format "%s/%s/%d" path
                               (substring (symbol-name alternative-key) 1) index))))
     ((and (or (listp type) (vectorp type)) type)
      (cl-loop for branch-type in (if (vectorp type) (append type nil) type)
               for index from 0 do
               (nl-llm-toolcall--harmony-xml-validate-string-schema
                (let ((branch (copy-sequence schema)))
                  (setq branch (plist-put branch :type branch-type))
                  branch)
                (format "%s/type/%d" path index))))
     ((and (equal type "string")
           (not (plist-get schema :nl-llm-toolcall-ref-name))
           (not (plist-member schema :const))
           (not (plist-member schema :enum)))
      (when (and (plist-member schema :pattern)
                 (not (stringp (plist-get schema :pattern))))
        (error "JSON schema error at %s: pattern must be a string" path))
      (when (and (plist-member schema :format)
                 (not (stringp (plist-get schema :format))))
        (error "JSON schema error at %s: format must be a string" path))))))

(defun nl-llm-toolcall--harmony-xml-versioned-uuid-format (schema)
  "Normalize b13726's recognized UUID version formats in SCHEMA."
  (let ((format-name (and (listp schema) (plist-get schema :format))))
    (if (and (equal (plist-get schema :type) "string")
             (stringp format-name)
             (string-match-p "\\`uuid[1-5]\\'" format-name))
        (plist-put (copy-sequence schema) :format "uuid")
      schema)))

(defun nl-llm-toolcall--harmony-xml-allof-component (schema)
  "Resolve a reference child before the b13726 allOf merger visits it."
  (let ((target (and (listp schema)
                    (plist-get schema :nl-llm-toolcall-ref-schema))))
    (nl-llm-toolcall--harmony-xml-unwrapping-allof
     (nl-llm-toolcall--harmony-xml-integer-schema-bounds (or target schema)))))

(defun nl-llm-toolcall--harmony-xml-unwrapping-allof (schema)
  "Resolve supported object and single-child allOf schemas like b13726."
  (setq schema
        (nl-llm-toolcall--harmony-xml-versioned-uuid-format
         (nl-llm-toolcall--harmony-xml-integer-schema-bounds schema)))
  (let* ((all-of (and (listp schema) (plist-get schema :allOf)))
         (children (and all-of (if (vectorp all-of) (append all-of nil) all-of))))
    (cond
     ((and (listp schema)
           (or (plist-member schema :properties)
               (and (plist-member schema :additionalProperties)
                    (not (eq (plist-get schema :additionalProperties) t)))))
      schema)
     ((and children (= (length children) 1)
           (cl-loop for tail on schema by #'cddr
                    always (memq (car tail) '(:allOf :title :description :$schema :$id))))
      (nl-llm-toolcall--harmony-xml-unwrapping-allof (car children)))
     ((and children
           (not (cl-some
                 (lambda (child)
                   (let ((child (nl-llm-toolcall--harmony-xml-allof-component child)))
                     (or (equal (plist-get child :type) "object")
                         (plist-member child :properties)
                         (and (plist-member child :additionalProperties)
                              (not (eq (plist-get child :additionalProperties) t))))))
                 children))
           (= 1 (cl-count-if-not
                 (lambda (child)
                   (let ((child (nl-llm-toolcall--harmony-xml-allof-component child)))
                     (or (nl-llm-toolcall--harmony-xml-schema-union child)
                         (plist-member child :enum)
                         (equal (plist-get child :type) "object")
                         (plist-member child :properties)
                         (and (plist-member child :additionalProperties)
                              (not (eq (plist-get child :additionalProperties) t))))))
                 children)))
      (nl-llm-toolcall--harmony-xml-unwrapping-allof
       (cl-find-if-not
        (lambda (child)
          (let ((child (nl-llm-toolcall--harmony-xml-allof-component child)))
            (or (nl-llm-toolcall--harmony-xml-schema-union child)
                (plist-member child :enum)
                (equal (plist-get child :type) "object")
                (plist-member child :properties)
                (and (plist-member child :additionalProperties)
                     (not (eq (plist-get child :additionalProperties) t))))))
        children)))
     ((and children
           (cl-every
            (lambda (child)
              (member (plist-get (nl-llm-toolcall--harmony-xml-allof-component child) :type)
                      '("integer" "number")))
            children))
      (let ((integer-child
             (cl-find-if
              (lambda (child)
                (equal (plist-get (nl-llm-toolcall--harmony-xml-allof-component child) :type)
                       "integer"))
              children)))
        (if (not integer-child)
            (nl-llm-toolcall--harmony-xml-unwrapping-allof (car children))
          (let ((minimum (- (expt 2 63)))
                (maximum (1- (expt 2 63)))
                (bounded nil))
            (dolist (child children)
              (setq child (nl-llm-toolcall--harmony-xml-allof-component child))
              (when (equal (plist-get child :type) "integer")
                (when (plist-member child :minimum)
                  (setq minimum (max minimum (plist-get child :minimum)) bounded t))
                (when (plist-member child :maximum)
                  (setq maximum (min maximum (plist-get child :maximum)) bounded t))))
            (when (> minimum maximum)
              (error "JSON schema allOf has an empty integer range"))
            (if bounded
                (list :type "integer" :minimum minimum :maximum maximum)
              (list :type "integer"))))))
     ((and children
           (cl-some (lambda (child)
                      (let ((child (nl-llm-toolcall--harmony-xml-allof-component child)))
                         (or (equal (plist-get child :type) "object")
                             (plist-member child :properties)
                             (nl-llm-toolcall--harmony-xml-schema-union child))))
                     children))
      (let ((properties nil)
            (required nil)
            (result (copy-sequence schema)))
        (dolist (child children)
          (setq child (nl-llm-toolcall--harmony-xml-allof-component child))
          (let ((union (nl-llm-toolcall--harmony-xml-schema-union child)))
            (if union
                (dolist (branch union)
                  (setq branch (nl-llm-toolcall--harmony-xml-allof-component branch))
                  (when (or (equal (plist-get branch :type) "object")
                            (plist-member branch :properties))
                    (setq properties (append properties (plist-get branch :properties)))))
              (when (or (equal (plist-get child :type) "object")
                        (plist-member child :properties))
                (setq properties (append properties (plist-get child :properties))
                      required (append required
                                       (cl-loop for tail on (plist-get child :properties) by #'cddr
                                                collect (substring (symbol-name (car tail)) 1))))))))
        (setq result (plist-put result :allOf nil)
              result (plist-put result :type "object")
              result (plist-put result :properties properties)
              result (plist-put result :required (delete-dups required)))
        result))
     ((and (listp schema) (plist-member schema :allOf))
      (list :type "object" :properties nil :additionalProperties :false))
     (t schema))))

(defun nl-llm-toolcall--harmony-xml-integer-range
    (minimum maximum &optional decimals-left nested)
  "Return llama.cpp's b13726 GBNF for integer bounds MINIMUM and MAXIMUM."
  (let ((int64-min (- (expt 2 63)))
        (int64-max (1- (expt 2 63)))
        (int-max (1- (expt 2 31)))
        (decimals-left (or decimals-left 16))
        (top-level (null nested)))
    (with-temp-buffer
      (cl-labels
          ((digit-range (from to)
             (insert "[")
             (insert-char from)
             (unless (= from to)
               (insert "-") (insert-char to))
             (insert "]"))
           (more-digits (min-digits max-digits)
             (insert "[0-9]")
             (unless (and (= min-digits max-digits) (= min-digits 1))
               (insert "{" (number-to-string min-digits))
               (unless (= min-digits max-digits)
                 (insert ",")
                 (unless (= max-digits int-max)
                   (insert (number-to-string max-digits))))
               (insert "}")))
           (uniform-range (from to)
             (let ((index 0))
               (while (and (< index (length from)) (< index (length to))
                           (= (aref from index) (aref to index)))
                 (setq index (1+ index)))
               (when (> index 0) (insert "\"" (substring from 0 index) "\""))
               (when (and (< index (length from)) (< index (length to)))
                 (when (> index 0) (insert " "))
                 (let* ((sub-length (- (length from) index 1))
                        (from-char (aref from index))
                        (to-char (aref to index))
                        (from-sub (substring from (1+ index)))
                        (to-sub (substring to (1+ index)))
                        (zeros (make-string sub-length ?0))
                        (nines (make-string sub-length ?9))
                        (to-reached nil))
                   (if (> sub-length 0)
                       (progn
                         (insert "(")
                         (if (equal from-sub zeros)
                             (progn (digit-range from-char (1- to-char))
                                    (insert " ") (more-digits sub-length sub-length))
                           (insert "[" (char-to-string from-char) "] ")
                           (insert "(") (uniform-range from-sub nines) (insert ")")
                           (when (< from-char (1- to-char))
                             (insert " | ")
                             (if (equal to-sub nines)
                                 (progn (digit-range (1+ from-char) to-char)
                                        (setq to-reached t))
                               (digit-range (1+ from-char) (1- to-char)))
                             (insert " ") (more-digits sub-length sub-length)))
                         (unless to-reached
                           (insert " | ") (digit-range to-char to-char)
                           (insert " ") (uniform-range zeros to-sub))
                         (insert ")"))
                     (digit-range from-char to-char)))))))
        (let ((has-min (/= minimum int64-min))
              (has-max (/= maximum int64-max)))
          (cond
           ((and has-min has-max)
            (cond
             ((and (< minimum 0) (< maximum 0))
              (insert "\"-\" (")
              (insert (nl-llm-toolcall--harmony-xml-integer-range
                       (- maximum) (- minimum)))
              (insert ")"))
             (t
              (when (< minimum 0)
                (insert "\"-\" (")
            (insert (nl-llm-toolcall--harmony-xml-integer-range 0 (- minimum)))
                (insert ") | ")
                (setq minimum 0))
              (let ((min-string (number-to-string minimum))
                    (max-string (number-to-string maximum)))
                (cl-loop for digits from (length min-string) below (length max-string) do
                         (uniform-range min-string (make-string digits ?9))
                         (setq min-string (concat "1" (make-string digits ?0)))
                         (insert " | "))
                (uniform-range min-string max-string)))))
           ((and has-min (< minimum 0))
            (insert "\"-\" (")
            (insert (nl-llm-toolcall--harmony-xml-integer-range
                     int64-min (- minimum) decimals-left t))
            (insert ") | [0] | [1-9] ")
            (more-digits 0 (1- decimals-left)))
           ((and has-min (= minimum 0))
            (if top-level
                (progn (insert "[0] | [1-9] ")
                       (more-digits 0 (max (1- decimals-left) 1)))
              (more-digits 1 decimals-left)))
           ((and has-min (<= minimum 9))
            (let ((digit (+ ?0 minimum))
                  (range-start (if top-level ?1 ?0))
                  (less-decimals (max (1- decimals-left) 1)))
              (when (> digit range-start)
                (digit-range range-start (1- digit))
                (insert " ") (more-digits 1 less-decimals) (insert " | "))
              (digit-range digit ?9) (insert " ") (more-digits 0 less-decimals)))
           (has-min
            (let* ((min-string (number-to-string minimum))
                   (length (length min-string))
                   (digit (aref min-string 0))
                   (less-decimals (max (1- decimals-left) 1))
                   (range-start (if top-level ?1 ?0)))
              (when (> digit range-start)
                (digit-range range-start (1- digit))
                (insert " ") (more-digits length less-decimals) (insert " | "))
              (digit-range digit digit) (insert " (")
              (insert (nl-llm-toolcall--harmony-xml-integer-range
                       (string-to-number (substring min-string 1)) int64-max
                       less-decimals t))
              (insert ")")
              (when (< digit ?9)
                (insert " | ") (digit-range (1+ digit) ?9)
                (insert " ") (more-digits (1- length) less-decimals))))
           ((and has-max (>= maximum 0))
            (when top-level
              (insert "\"-\" [1-9] ") (more-digits 0 (max (1- decimals-left) 1))
              (insert " | "))
            (insert (nl-llm-toolcall--harmony-xml-integer-range
                     0 maximum decimals-left nil)))
           (has-max
            (insert "\"-\" (")
            (insert (nl-llm-toolcall--harmony-xml-integer-range
                     (- maximum) int64-max decimals-left t))
            (insert ")"))
           (t (insert "integer"))))
        (buffer-string)))))

(defun nl-llm-toolcall--harmony-xml-ref-schema-rules (schema quote)
  "Return the rule and dependencies for resolved reference SCHEMA."
  (let* ((name (plist-get schema :nl-llm-toolcall-ref-name))
         (target (plist-get schema :nl-llm-toolcall-ref-schema))
         (result (and target
                      (nl-llm-toolcall--harmony-xml-union-branch target name quote)))
         (rules (and result (cadr result))))
    (when (and result
               (not (cl-some (lambda (line)
                               (string-prefix-p (concat name " ::= ") line))
                             rules)))
      (push (format "%s ::= %s\n" name (car result)) rules))
    (list name rules (and result (nth 2 result)))))

(defun nl-llm-toolcall--harmony-xml-union-branch (schema name quote)
  "Return the value, rules, and type markers for union branch SCHEMA at NAME."
  (setq schema (nl-llm-toolcall--harmony-xml-unwrapping-allof schema))
  (let* ((type (plist-get schema :type))
         (const-p (plist-member schema :const))
         (const (plist-get schema :const))
         (enum (plist-get schema :enum))
         (union (nl-llm-toolcall--harmony-xml-schema-union schema))
         (properties (plist-get schema :properties))
         (pattern (plist-get schema :pattern))
         (format-name (plist-get schema :format))
         (minimum (nl-llm-toolcall--harmony-xml-schema-count schema :minLength 0))
         (maximum (nl-llm-toolcall--harmony-xml-schema-count schema :maxLength 2147483647))
         (integer-min (plist-get schema :minimum))
         (integer-max (plist-get schema :maximum))
         (rules nil) (types (and type (list type))) (value nil))
    (cond
     ((plist-get schema :nl-llm-toolcall-ref-name)
      (let ((reference (nl-llm-toolcall--harmony-xml-ref-schema-rules schema quote)))
        (setq value name rules (cadr reference)
              types (append (nth 2 reference) types))
        (unless (equal name (car reference))
          (push (format "%s ::= %s\n" name (car reference)) rules))))
     (const-p
      (setq value name
            rules (list (format "%s ::= %s\n" name
                               (funcall quote (nl-llm-toolcall--json-serialize-value const)))))
      )
     (enum
      (setq value name
            rules (list (format "%s ::= (%s)\n" name
                               (mapconcat (lambda (item)
                                            (funcall quote
                                                     (nl-llm-toolcall--json-serialize-value item)))
                                          enum " | ")))))
     (union
      (let ((alternatives nil) (nested-rules nil))
        (cl-loop for branch in union for index from 0 do
                 (let* ((branch-name (format "%s-%d" name index))
                        (result (nl-llm-toolcall--harmony-xml-union-branch
                                 branch branch-name quote)))
                   (push (car result) alternatives)
                   (setq nested-rules (append nested-rules (cadr result))
                         types (append (nth 2 result) types))))
        (setq value name
              rules (append (list (format "%s ::= %s\n" name
                                          (mapconcat #'identity
                                                     (nreverse alternatives) " | "))) 
                            nested-rules))))
     ((equal type "integer")
      (if (or integer-min integer-max)
          (setq value name
                rules (list (format "%s ::= (%s)\n" name
                                    (nl-llm-toolcall--harmony-xml-integer-range
                                     (or integer-min (- (expt 2 63)))
                                     (or integer-max (1- (expt 2 63)))))))
        (setq value "integer")))
     ((member type '("number" "boolean" "null")) (setq value type))
     ((and (equal type "string") pattern)
      (setq value name
            rules (list (or (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                             pattern name quote)
                            (format "%s ::= string\n" name)))))
     ((and (equal type "string") (equal format-name "uuid"))
      (setq value "uuid" types (cons "uuid" types)))
     ((and (equal type "string")
           (member format-name '("date" "time" "date-time")))
      (setq value name types (cons format-name types)
            rules (list (format "%s ::= %s-string\n" name format-name))))
     ((and (equal type "string")
           (or (> minimum 0) (/= maximum 2147483647)))
      (let* ((maximum (max minimum maximum))
             (has-maximum (/= maximum 2147483647))
             (repeat (cond ((= maximum 0) "")
                           ((and (= minimum 0) (= maximum 1)) "char?")
                           ((and (= minimum 1) (not has-maximum)) "char+")
                           ((and (= minimum 0) (not has-maximum)) "char*")
                           (t (format "char{%d,%s}" minimum
                                      (if has-maximum (number-to-string maximum) ""))))))
        (setq value name
              rules (list (format "%s ::= %s %s %s\n" name
                                 (funcall quote "\"") repeat (funcall quote "\"")))))
      )
     ((equal type "string") (setq value "string"))
     ((and (equal type "object")
           (or properties
               (plist-member schema :properties)
               (and (plist-member schema :additionalProperties)
                    (not (eq (plist-get schema :additionalProperties) t)))))
      (let ((nested (nl-llm-toolcall--harmony-xml-object-schema-rules
                     schema name quote)))
        (setq value name rules (car nested) types (append (cdr nested) types))))
     ((and (equal type "array")
           (or (plist-member schema :items)
               (nl-llm-toolcall--harmony-xml-tuple-items-p schema)))
      (let ((nested (nl-llm-toolcall--harmony-xml-nested-array-rules
                     schema name quote)))
        (setq value name rules (car nested) types (append (cdr nested) types))))
     ((equal type "object")
      (setq value name rules (list (format "%s ::= object\n" name))))
     ((equal type "array") (setq value "array"))
     (t (setq value name rules (list (format "%s ::= value\n" name)))))
    (list value rules (delete-dups types))))

(defun nl-llm-toolcall--harmony-xml-tuple-items-p (schema)
  "Return non-nil when SCHEMA has a tuple-form item list."
  (let ((items (and (listp schema)
                    (if (plist-member schema :items)
                        (plist-get schema :items)
                      (plist-get schema :prefixItems)))))
    (and (listp schema) (or (plist-member schema :items)
                            (plist-member schema :prefixItems))
         (or (and (vectorp items) (not (stringp items)))
             (and (listp items)
                  (or (null items) (not (keywordp (car items)))))))))

(defun nl-llm-toolcall--harmony-xml-nested-array-rules (schema name quote &optional path)
  "Build recursive GBNF rules for array SCHEMA under NAME."
  (setq schema (nl-llm-toolcall--harmony-xml-unwrapping-allof schema))
  (if (nl-llm-toolcall--harmony-xml-tuple-items-p schema)
      (let ((items (append (if (plist-member schema :items)
                               (plist-get schema :items)
                             (plist-get schema :prefixItems)) nil))
            (names nil) (rules nil) (types nil))
        (cl-loop for item in items for index from 0 do
                 (let* ((item-name (format "%s-tuple-%d" name index))
                        (result (nl-llm-toolcall--harmony-xml-union-branch
                                 item item-name quote))
                        (item-rules (cadr result))
                        (item-value
                         (if (member (car result)
                                     '("integer" "number" "string" "boolean"
                                       "null" "object" "array" "json-value"))
                             (car result) item-name)))
                   (push item-value names)
                   (when (and result
                              (not (member (car result)
                                           '("integer" "number" "string" "boolean"
                                             "null" "object" "array" "json-value")))
                              (not (cl-some
                                    (lambda (line)
                                      (string-prefix-p (concat item-name " ::= ") line))
                                    item-rules)))
                     (push (format "%s ::= %s\n" item-name (car result)) item-rules))
                   (setq rules (append rules item-rules)
                         types (append (nth 2 result) types))))
        (let ((rule (format "%s ::= %s space %s space %s\n" name
                            (funcall quote "[")
                            (mapconcat #'identity (nreverse names)
                                       (concat " " (funcall quote ",") " space "))
                            (funcall quote "]"))))
          (cons (cons rule (sort rules #'string<)) (delete-dups types))))
    (nl-llm-toolcall--harmony-xml-nested-array-simple-rules schema name quote path)))

(defun nl-llm-toolcall--harmony-xml-nested-array-simple-rules
    (schema name quote &optional path)
  "Build repeated-item GBNF rules for array SCHEMA under NAME."
  (setq schema (nl-llm-toolcall--harmony-xml-unwrapping-allof schema))
  (let* ((items (nl-llm-toolcall--harmony-xml-unwrapping-allof
                 (plist-get schema :items)))
         (item-type (plist-get items :type))
         (item-ref-name (plist-get items :nl-llm-toolcall-ref-name))
         (item-const-p (plist-member items :const))
         (item-const (plist-get items :const))
         (item-enum (plist-get items :enum))
         (item-union (nl-llm-toolcall--harmony-xml-schema-union items))
         (item-properties (plist-get items :properties))
         (nested-items (plist-get items :items))
         (item-pattern (plist-get items :pattern))
         (item-format (plist-get items :format))
         (item-min-length (nl-llm-toolcall--harmony-xml-schema-count
                           items :minLength 0 (and path (concat path "/items"))))
         (item-max-length (nl-llm-toolcall--harmony-xml-schema-count
                           items :maxLength 2147483647 (and path (concat path "/items"))))
         (item-minimum (plist-get items :minimum))
         (item-maximum (plist-get items :maximum))
         (item-value
          (cond (item-ref-name (concat name "-item"))
                ((or item-const-p item-enum item-union
                     (and (equal item-type "object")
                          (or item-properties
                              (and (plist-member items :additionalProperties)
                                   (not (eq (plist-get items :additionalProperties)
                                            t)))))
                     (and (equal item-type "array") nested-items)
                     (and (equal item-type "string")
                          (or item-pattern
                              (member item-format '("date" "time" "date-time"))
                              (> item-min-length 0)
                              (/= item-max-length 2147483647))))
                 (concat name "-item"))
                ((and (equal item-type "string") (equal item-format "uuid")) "uuid")
                ((equal item-type "integer")
                 (if (or (plist-member items :minimum) (plist-member items :maximum))
                     (concat name "-item")
                   "integer"))
                ((equal item-type "number") "number")
                ((equal item-type "boolean") "boolean")
                ((equal item-type "null") "null")
                ((equal item-type "string") "string")
                ((equal item-type "object") "object")
                ((equal item-type "array") "array")
                (t "json-value")))
         (min-items (nl-llm-toolcall--harmony-xml-schema-count schema :minItems 0 path))
         (max-items (max min-items
                         (nl-llm-toolcall--harmony-xml-schema-count
                          schema :maxItems 2147483647 path)))
         (has-max (/= max-items 2147483647))
         (separator (concat "(" (funcall quote ",") " space " item-value ")"))
         (repeat-min (if (= min-items 0) 0 (1- min-items)))
         (repeat-max (if (= max-items 0) 0
                       (if has-max (1- max-items) 2147483647)))
         (repeat (cond ((= repeat-max 0) "")
                       ((and (= repeat-min 0) (= repeat-max 1)) (concat separator "?"))
                       ((and (= repeat-min 1) (not has-max)) (concat separator "+"))
                       ((and (= repeat-min 0) (not has-max)) (concat separator "*"))
                       (t (format "%s{%d,%s}" separator repeat-min
                                  (if has-max (number-to-string repeat-max) "")))))
         (items-rule
          (cond ((= max-items 0) "")
                ((and (= min-items 0) (= max-items 1)) (concat item-value "?"))
                (t (let ((body (if (or (> min-items 0) (not (string-empty-p repeat)))
                                   (concat item-value " " repeat)
                                 item-value)))
                     (if (= min-items 0) (concat "(" body ")?") body)))))
         (rule (format "%s ::= %s space %s space %s\n" name
                       (funcall quote "[")
                       items-rule
                       (funcall quote "]")))
         (rules nil) (types nil))
    (when item-type (push item-type types))
    (when item-ref-name
      (let ((reference (nl-llm-toolcall--harmony-xml-ref-schema-rules items quote)))
        (setq rules (append (cadr reference) rules)
              types (append (nth 2 reference) types))
        (push (format "%s ::= %s\n" item-value (car reference)) rules)))
    (when item-const-p
      (push (format "%s ::= %s\n" item-value
                    (funcall quote (nl-llm-toolcall--json-serialize-value item-const)))
            rules))
    (when (and (equal item-type "integer")
               (or (plist-member items :minimum) (plist-member items :maximum)))
      (push (format "%s ::= (%s)\n" item-value
                    (nl-llm-toolcall--harmony-xml-integer-range
                     (or item-minimum (- (expt 2 63)))
                     (or item-maximum (1- (expt 2 63)))))
            rules))
    (when item-enum
      (push (format "%s ::= (%s)\n" item-value
                    (mapconcat (lambda (item)
                                 (funcall quote
                                          (nl-llm-toolcall--json-serialize-value item)))
                               item-enum " | "))
            rules))
    (when item-union
      (let ((alternatives nil) (branch-rules nil))
        (cl-loop for branch in item-union for index from 0 do
                 (let ((result
                        (nl-llm-toolcall--harmony-xml-union-branch
                         branch (format "%s-%d" item-value index) quote)))
                   (push (car result) alternatives)
                   (setq branch-rules (append branch-rules (cadr result))
                         types (append (nth 2 result) types))))
        (push (format "%s ::= %s\n" item-value
                      (mapconcat #'identity (nreverse alternatives) " | "))
              rules)
        (dolist (line branch-rules) (push line rules))))
    (when (and (equal item-type "object")
               (or item-properties
                   (and (plist-member items :additionalProperties)
                        (not (eq (plist-get items :additionalProperties) t)))))
      (let ((nested (nl-llm-toolcall--harmony-xml-object-schema-rules
                     items item-value quote)))
        (setq rules (append (car nested) rules)
              types (append (cdr nested) types))))
    (when (and (equal item-type "array") nested-items)
      (let ((nested (nl-llm-toolcall--harmony-xml-nested-array-rules
                     items item-value quote)))
        (setq rules (append (car nested) rules)
              types (append (cdr nested) types))))
    (when (and (equal item-type "string") item-pattern)
      (push (or (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                 item-pattern item-value quote)
                (format "%s ::= string\n" item-value))
            rules))
    (when (and (equal item-type "string") item-format (null item-pattern)
               (member item-format '("date" "time" "date-time" "uuid")))
      (push item-format types)
      (unless (equal item-format "uuid")
        (push (format "%s ::= %s-string\n" item-value item-format) rules)))
    (when (and (equal item-type "string") (null item-pattern)
               (or (> item-min-length 0) (/= item-max-length 2147483647)))
      (let* ((maximum (max item-min-length item-max-length))
             (has-maximum (/= maximum 2147483647))
             (repeat (cond ((= maximum 0) "")
                           ((and (= item-min-length 0) (= maximum 1)) "char?")
                           ((and (= item-min-length 1) (not has-maximum)) "char+")
                           ((and (= item-min-length 0) (not has-maximum)) "char*")
                           (t (format "char{%d,%s}" item-min-length
                                      (if has-maximum (number-to-string maximum) ""))))))
        (push (format "%s ::= %s %s %s\n" item-value (funcall quote "\"")
                      repeat (funcall quote "\""))
              rules)))
    (cons (cons rule (nreverse rules)) types)))

(defun nl-llm-toolcall--harmony-xml-register-property-rule
    (name key value quote definitions)
  "Register property KEY's VALUE rule under NAME like b13726."
  (let* ((base (format "%s-%s-kv" name key))
         (rule-body
          (format "%s space %s space %s"
                  (funcall quote (concat "\"" key "\""))
                  (funcall quote ":") value))
         (same (cl-find-if (lambda (entry)
                             (and (equal key (nth 1 entry))
                                  (equal rule-body (nth 3 entry))))
                           definitions)))
    (if same
        (list (car same) definitions)
      (let ((rule-name base) (suffix 0))
        (while (cl-some (lambda (entry) (equal rule-name (car entry))) definitions)
          (setq rule-name (format "%s%d" base suffix)
                suffix (1+ suffix)))
        (list rule-name (cons (list rule-name key value rule-body) definitions))))))

(defun nl-llm-toolcall--harmony-xml-object-schema-rules (schema name quote &optional path)
  "Return b13726-style object rules and primitive types from SCHEMA."
  (setq schema (nl-llm-toolcall--harmony-xml-unwrapping-allof schema)
        path (or path "#"))
  (let ((properties (plist-get schema :properties))
        (required (plist-get schema :required))
        (has-additional (plist-member schema :additionalProperties))
        (additional (nl-llm-toolcall--harmony-xml-unwrapping-allof
                     (plist-get schema :additionalProperties)))
        (open-empty (and (null (plist-get schema :properties))
                         (eq (plist-get schema :additionalProperties) t)))
        (closed-empty (and (null (plist-get schema :properties))
                           (plist-member schema :additionalProperties)
                           (eq (plist-get schema :additionalProperties) :false)))
        (rules nil) (types nil) (required-keys nil) (optional-keys nil)
        (kv-rules nil) (kv-definitions nil) (kv-name-map nil)
        (additional-key-name nil) (child-name-counts nil))
    (cl-loop for (key child) on properties by #'cddr do
             (let* ((key-name (substring (symbol-name key) 1))
                    (child-name-index (or (cdr (assoc key-name child-name-counts)) 0))
                    (child-value-name
                     (if (= child-name-index 0)
                         (format "%s-%s" name key-name)
                       (format "%s-%s%d" name key-name (1- child-name-index))))
                    (_ (setq child-name-counts
                             (cons (cons key-name (1+ child-name-index))
                                   (cl-remove key-name child-name-counts
                                              :key #'car :test #'equal))))
                    (child-path (concat path "/properties/" key-name))
                    (child
                     (let ((child-schema
                            (nl-llm-toolcall--harmony-xml-unwrapping-allof child)))
                       (when (eq child-schema :false)
                         (error "JSON schema error at %s: false schema is not supported"
                                child-path))
                       (nl-llm-toolcall--harmony-xml-validate-string-schema
                        child-schema child-path)
                       child-schema))
                    (child-ref-name (plist-get child :nl-llm-toolcall-ref-name))
                    (child-type (plist-get child :type))
                    (child-const-p (plist-member child :const))
                    (child-const (plist-get child :const))
                    (child-enum (plist-get child :enum))
                    (child-union (nl-llm-toolcall--harmony-xml-schema-union child))
                    (child-properties (plist-get child :properties))
                    (child-items
                     (nl-llm-toolcall--harmony-xml-unwrapping-allof
                      (plist-get child :items)))
                    (child-pattern (plist-get child :pattern))
                    (child-format (plist-get child :format))
                    (child-min-length (nl-llm-toolcall--harmony-xml-schema-count
                                       child :minLength 0 child-path))
                    (child-max-length (nl-llm-toolcall--harmony-xml-schema-count
                                       child :maxLength 2147483647 child-path))
                    (item-const-p (and (listp child-items)
                                       (plist-member child-items :const)))
                    (item-const (and (listp child-items)
                                     (plist-get child-items :const)))
                    (item-enum (and (listp child-items)
                                    (plist-get child-items :enum)))
                    (item-properties (and (listp child-items)
                                          (plist-get child-items :properties)))
                    (item-pattern (and (listp child-items)
                                       (plist-get child-items :pattern)))
                    (item-format (and (listp child-items)
                                      (plist-get child-items :format)))
                    (item-min-length (or (and (listp child-items)
                                              (plist-get child-items :minLength)) 0))
                    (item-max-length (or (and (listp child-items)
                                              (plist-get child-items :maxLength)) 2147483647))
                    (item-items (and (listp child-items)
                                     (plist-get child-items :items)))
                    (item-union (and (listp child-items)
                                     (nl-llm-toolcall--harmony-xml-schema-union
                                      child-items)))
                    (child-value
                     (cond (child-ref-name child-value-name)
                           (child-const-p child-value-name)
                           (child-enum child-value-name)
                           (child-union child-value-name)
                           ((and (equal child-type "object")
                                 (or child-properties
                                     (and (plist-member child :additionalProperties)
                                          (not (eq (plist-get child :additionalProperties) t)))))
                            child-value-name)
                           ((and (equal child-type "array")
                                 (or (plist-member child :items)
                                     (nl-llm-toolcall--harmony-xml-tuple-items-p child)))
                            child-value-name)
                           ((equal child-type "integer")
                            (if (or (plist-member child :minimum)
                                    (plist-member child :maximum))
                                child-value-name
                              "integer"))
                           ((equal child-type "number") "number")
                           ((equal child-type "boolean") "boolean")
                           ((equal child-type "null") "null")
                           ((and (equal child-type "string")
                                 (equal child-format "uuid") (null child-pattern)) "uuid")
                           ((and (equal child-type "string")
                                 (or child-pattern
                                     (member child-format '("date" "time" "date-time"))
                                     (> child-min-length 0)
                                     (/= child-max-length 2147483647)))
                            child-value-name)
                           ((equal child-type "string") "string")
                           ((equal child-type "object") "object")
                           ((equal child-type "array") "json-value")
                           (t "json-value"))))
               (when child-type (push child-type types))
               (when child-const-p
                 (push (format "%s ::= %s\n" child-value
                               (funcall quote
                                        (nl-llm-toolcall--json-serialize-value child-const)))
                       rules))
               (when child-enum
                 (push (format "%s ::= (%s)\n" child-value
                               (mapconcat (lambda (item)
                                            (funcall quote
                                                     (nl-llm-toolcall--json-serialize-value item)))
                                          child-enum " | "))
                       rules))
               (when child-ref-name
                 (let ((reference
                        (nl-llm-toolcall--harmony-xml-ref-schema-rules child quote)))
                   (dolist (line (cadr reference)) (push line rules))
                   (push (format "%s ::= %s\n" child-value (car reference)) rules)
                   (setq types (append (nth 2 reference) types))))
               (when (and (equal child-type "integer")
                          (or (plist-member child :minimum)
                              (plist-member child :maximum)))
                 (push (format "%s ::= (%s)\n" child-value
                               (nl-llm-toolcall--harmony-xml-integer-range
                                (or (plist-get child :minimum) (- (expt 2 63)))
                                (or (plist-get child :maximum) (1- (expt 2 63)))))
                       rules))
               (when child-union
                 (let ((alternatives nil) (branch-rules nil))
                   (cl-loop for branch in child-union for branch-index from 0 do
                            (let* ((branch-type (plist-get branch :type))
                                   (branch-name (format "%s-%d" child-value branch-index))
                                   (branch-properties (plist-get branch :properties))
                                   (branch-items (plist-get branch :items))
                                   (branch-const-p (plist-member branch :const))
                                   (branch-const (plist-get branch :const))
                                   (branch-enum (plist-get branch :enum))
                                   (branch-pattern (plist-get branch :pattern))
                                   (branch-value
                                    (cond (branch-const-p
                                           (setq branch-rules
                                                 (append branch-rules
                                                         (list (format "%s ::= %s\n" branch-name
                                                                       (funcall quote
                                                                                (nl-llm-toolcall--json-serialize-value
                                                                                 branch-const))))))
                                           branch-name)
                                          (branch-enum
                                           (setq branch-rules
                                                 (append branch-rules
                                                         (list (format "%s ::= (%s)\n" branch-name
                                                                       (mapconcat
                                                                        (lambda (item)
                                                                          (funcall quote
                                                                                   (nl-llm-toolcall--json-serialize-value
                                                                                    item)))
                                                                        branch-enum " | ")))))
                                           branch-name)
                                          ((and (equal branch-type "string") branch-pattern)
                                           (setq branch-rules
                                                 (append branch-rules
                                                         (list (or
                                                                (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                                                                 branch-pattern branch-name quote)
                                                                (format "%s ::= string\n" branch-name)))))
                                           branch-name)
                                          ((equal branch-type "integer") "integer")
                                          ((equal branch-type "number") "number")
                                          ((equal branch-type "boolean") "boolean")
                                          ((equal branch-type "null") "null")
                                          ((equal branch-type "string") "string")
                                          ((and (equal branch-type "object")
                                                (or branch-properties
                                                    (plist-member branch :properties)
                                                    (and (plist-member branch :additionalProperties)
                                                         (not (eq (plist-get branch :additionalProperties)
                                                                  t)))))
                                           (let ((nested
                                                  (nl-llm-toolcall--harmony-xml-object-schema-rules
                                                   branch branch-name quote)))
                                             (setq branch-rules
                                                   (append branch-rules (car nested))
                                                   types (append (cdr nested) types))
                                             branch-name))
                                          ((and (equal branch-type "array") branch-items)
                                           (let ((nested
                                                  (nl-llm-toolcall--harmony-xml-nested-array-rules
                                                   branch branch-name quote)))
                                             (setq branch-rules
                                                   (append branch-rules (car nested))
                                                   types (append (cdr nested) types))
                                             branch-name))
                                          ((equal branch-type "object") "object")
                                          ((equal branch-type "array") "array")
                                          (t "json-value"))))
                              (push branch-value alternatives)
                              (when branch-type (push branch-type types))))
                   (push (format "%s ::= %s\n" child-value
                                 (mapconcat #'identity (nreverse alternatives) " | "))
                         rules)
                   (dolist (line branch-rules) (push line rules))))
               (when (and (equal child-type "object")
                          (or child-properties
                              (and (plist-member child :additionalProperties)
                                   (not (eq (plist-get child :additionalProperties) t)))))
                 (let ((nested (nl-llm-toolcall--harmony-xml-object-schema-rules
                                child child-value quote child-path)))
                   (dolist (line (car nested)) (push line rules))
                   (setq types (append (cdr nested) types))))
               (when (and (equal child-type "string") child-pattern)
                 (push (or (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                            child-pattern child-value quote)
                           (format "%s ::= string\n" child-value))
                       rules))
               (when (and (equal child-type "string") child-format (null child-pattern)
                          (member child-format '("date" "time" "date-time" "uuid")))
                 (push child-format types)
                 (unless (equal child-format "uuid")
                   (push (format "%s ::= %s-string\n" child-value child-format) rules)))
               (when (and (equal child-type "string") (null child-pattern)
                          (or (> child-min-length 0)
                              (/= child-max-length 2147483647)))
                 (let* ((maximum (max child-min-length child-max-length))
                        (has-maximum (/= maximum 2147483647))
                        (repeat (cond ((= maximum 0) "")
                                      ((and (= child-min-length 0) (= maximum 1)) "char?")
                                      ((and (= child-min-length 1) (not has-maximum)) "char+")
                                      ((and (= child-min-length 0) (not has-maximum)) "char*")
                                      (t (format "char{%d,%s}" child-min-length
                                                 (if has-maximum
                                                     (number-to-string maximum) ""))))))
                   (push (format "%s ::= %s %s %s\n" child-value
                                 (funcall quote "\"") repeat (funcall quote "\""))
                         rules)))
               (when (and (equal child-type "array")
                          (plist-member child :items)
                          (not (nl-llm-toolcall--harmony-xml-tuple-items-p child)))
                 (let* ((item-type (plist-get child-items :type))
                 (item-value (if (or item-const-p item-enum item-union
                                    (and (equal item-type "integer")
                                         (or (plist-member child-items :minimum)
                                             (plist-member child-items :maximum)))
                                            (and (equal item-type "object")
                                                 (or item-properties
                                                     (and
                                                      (plist-member child-items
                                                                    :additionalProperties)
                                                      (not
                                                       (eq
                                                        (plist-get child-items
                                                                   :additionalProperties)
                                                        t)))))
                                            (and (equal item-type "array") item-items)
                                            (and (equal item-type "string")
                                                 (or item-pattern
                                                     (member item-format
                                                             '("date" "time" "date-time"))
                                                     (> item-min-length 0)
                                                     (/= item-max-length 2147483647))))
                                        (concat child-value "-item")
                                      (cond ((equal item-type "integer") "integer")
                                          ((equal item-type "number") "number")
                                          ((equal item-type "boolean") "boolean")
                                          ((equal item-type "null") "null")
                                          ((and (equal item-type "string")
                                                (equal item-format "uuid")) "uuid")
                                          ((equal item-type "string") "string")
                                          (t "json-value"))))
                        (min-items (nl-llm-toolcall--harmony-xml-schema-count
                                    child :minItems 0 child-path))
                        (max-items (max min-items
                                        (nl-llm-toolcall--harmony-xml-schema-count
                                         child :maxItems 2147483647 child-path)))
                        (has-max (/= max-items 2147483647))
                        (separator (concat "(" (funcall quote ",") " space " item-value ")"))
                        (repeat-min (if (= min-items 0) 0 (1- min-items)))
                        (repeat-max (if (= max-items 0) 0
                                      (if has-max (1- max-items) 2147483647)))
                        (repeat
                         (cond ((= repeat-max 0) "")
                               ((and (= repeat-min 0) (= repeat-max 1)) (concat separator "?"))
                               ((and (= repeat-min 1) (not has-max)) (concat separator "+"))
                               ((and (= repeat-min 0) (not has-max)) (concat separator "*"))
                               (t (format "%s{%d,%s}" separator repeat-min
                                          (if has-max (number-to-string repeat-max) "")))))
                        (items-rule
                         (cond ((= max-items 0) "")
                               ((and (= min-items 0) (= max-items 1)) (concat item-value "?"))
                               (t (let ((body (if (or (> min-items 0)
                                                      (not (string-empty-p repeat)))
                                                  (concat item-value " " repeat)
                                                item-value)))
                                    (if (= min-items 0) (concat "(" body ")?") body))))))
                   (when item-type (push item-type types))
                   (when item-const-p
                     (push (format "%s ::= %s\n" item-value
                                   (funcall quote
                                            (nl-llm-toolcall--json-serialize-value item-const)))
                           rules))
                   (when item-enum
                     (push (format "%s ::= (%s)\n" item-value
                                   (mapconcat (lambda (item)
                                                (funcall quote
                                                         (nl-llm-toolcall--json-serialize-value item)))
                                              item-enum " | "))
                           rules))
                   (when item-union
                     (let ((alternatives nil) (branch-rules nil))
                       (cl-loop for branch in item-union for branch-index from 0 do
                                (let ((result
                                       (nl-llm-toolcall--harmony-xml-union-branch
                                        branch (format "%s-%d" item-value branch-index) quote)))
                                  (push (car result) alternatives)
                                  (setq branch-rules (append branch-rules (cadr result))
                                        types (append (nth 2 result) types))))
                       (push (format "%s ::= %s\n" item-value
                                     (mapconcat #'identity (nreverse alternatives) " | "))
                             rules)
                       (dolist (line branch-rules) (push line rules))))
                   (when (and (equal item-type "integer")
                              (or (plist-member child-items :minimum)
                                  (plist-member child-items :maximum)))
                     (push (format "%s ::= (%s)\n" item-value
                                   (nl-llm-toolcall--harmony-xml-integer-range
                                    (or (plist-get child-items :minimum) (- (expt 2 63)))
                                    (or (plist-get child-items :maximum) (1- (expt 2 63)))))
                           rules))
                   (when (and (equal item-type "object")
                              (or item-properties
                                  (and (plist-member child-items :additionalProperties)
                                       (not (eq (plist-get child-items
                                                           :additionalProperties)
                                                t)))))
                     (let ((item-rules
                            (nl-llm-toolcall--harmony-xml-object-schema-rules
                             child-items item-value quote (concat child-path "/items"))))
                       (dolist (line (car item-rules)) (push line rules))
                       (setq types (append (cdr item-rules) types))))
                   (when (and (equal item-type "array") item-items)
                     (let ((item-rules
                            (nl-llm-toolcall--harmony-xml-nested-array-rules
                             child-items item-value quote (concat child-path "/items"))))
                       (dolist (line (car item-rules)) (push line rules))
                       (setq types (append (cdr item-rules) types))))
                   (when (and (equal item-type "string") item-pattern)
                     (push (or (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                                item-pattern item-value quote)
                               (format "%s ::= string\n" item-value))
                           rules))
                   (when (and (equal item-type "string") item-format (null item-pattern)
                              (member item-format '("date" "time" "date-time" "uuid")))
                     (push item-format types)
                     (unless (equal item-format "uuid")
                       (push (format "%s ::= %s-string\n" item-value item-format) rules)))
                   (when (and (equal item-type "string") (null item-pattern)
                              (or (> item-min-length 0)
                                  (/= item-max-length 2147483647)))
                     (let* ((maximum (max item-min-length item-max-length))
                            (has-maximum (/= maximum 2147483647))
                            (repeat (cond ((= maximum 0) "")
                                          ((and (= item-min-length 0) (= maximum 1)) "char?")
                                          ((and (= item-min-length 1) (not has-maximum)) "char+")
                                          ((and (= item-min-length 0) (not has-maximum)) "char*")
                                          (t (format "char{%d,%s}" item-min-length
                                                     (if has-maximum
                                                         (number-to-string maximum) ""))))))
                       (push (format "%s ::= %s %s %s\n" item-value
                                     (funcall quote "\"") repeat (funcall quote "\""))
                             rules)))
                   (push (format "%s ::= %s space %s space %s\n"
                                 child-value (funcall quote "[") items-rule
                                 (funcall quote "]")) rules)))
               (when (and (equal child-type "array")
                          (nl-llm-toolcall--harmony-xml-tuple-items-p child))
                 (let ((nested
                        (nl-llm-toolcall--harmony-xml-nested-array-rules
                         child child-value quote child-path)))
                   (dolist (line (car nested)) (push line rules))
                   (setq types (append (cdr nested) types))))
               (let ((registered
                      (nl-llm-toolcall--harmony-xml-register-property-rule
                       name key-name child-value quote kv-definitions)))
                 (setq kv-definitions (cadr registered)
                       kv-name-map
                       (cons (cons key-name (car registered))
                             (cl-remove key-name kv-name-map
                                        :key #'car :test #'equal))))
               (if (member key-name required)
                   (push key-name required-keys)
                 (push key-name optional-keys))))
    (setq kv-rules (nreverse kv-rules)
          required-keys (nreverse required-keys)
          optional-keys (nreverse optional-keys))
    (when open-empty
      (push "object" types)
      (push "object ::= \"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"\n" rules)
      (push "value ::= object | array | string | number | boolean | null\n" rules))
    (when (and (eq additional t) (not open-empty))
      (push "value ::= object | array | string | number | boolean | null\n" rules))
    (when (and has-additional additional (not (eq additional :false))
               (not open-empty))
      (let* ((sub-name (concat name "-additional"))
             (key-name (concat sub-name "-k"))
             (value-schema (and (listp additional) (plist-get additional :type)))
             (value-ref-name (and (listp additional)
                                  (plist-get additional :nl-llm-toolcall-ref-name)))
             (value-minimum (and (listp additional) (plist-get additional :minimum)))
             (value-maximum (and (listp additional) (plist-get additional :maximum)))
             (value-properties (and (listp additional)
                                    (plist-get additional :properties)))
             (value-items (and (listp additional)
                               (nl-llm-toolcall--harmony-xml-unwrapping-allof
                                (plist-get additional :items))))
             (value-item-type (and (listp value-items)
                                   (plist-get value-items :type)))
             (value-item-properties (and (listp value-items)
                                         (plist-get value-items :properties)))
             (value-item-const-p (and (listp value-items)
                                      (plist-member value-items :const)))
             (value-item-const (and (listp value-items)
                                    (plist-get value-items :const)))
             (value-item-enum (and (listp value-items)
                                   (plist-get value-items :enum)))
             (value-item-union (and (listp value-items)
                                    (nl-llm-toolcall--harmony-xml-schema-union
                                     value-items)))
             (value-item-pattern (and (listp value-items)
                                      (plist-get value-items :pattern)))
             (value-item-format (and (listp value-items)
                                     (plist-get value-items :format)))
             (value-item-min-length (or (and (listp value-items)
                                             (plist-get value-items :minLength)) 0))
             (value-item-max-length (or (and (listp value-items)
                                             (plist-get value-items :maxLength)) 2147483647))
             (value-item-minimum (and (listp value-items)
                                      (plist-get value-items :minimum)))
             (value-item-maximum (and (listp value-items)
                                      (plist-get value-items :maximum)))
             (value-pattern (and (listp additional) (plist-get additional :pattern)))
             (value-format (and (listp additional) (plist-get additional :format)))
             (value-min-length (if (listp additional)
                                   (nl-llm-toolcall--harmony-xml-schema-count
                                    additional :minLength 0)
                                 0))
             (value-max-length (if (listp additional)
                                   (nl-llm-toolcall--harmony-xml-schema-count
                                    additional :maxLength 2147483647)
                                 2147483647))
             (value-const-p (and (listp additional)
                                 (plist-member additional :const)))
             (value-const (and (listp additional) (plist-get additional :const)))
             (value-enum (and (listp additional) (plist-get additional :enum)))
             (value-union (and (listp additional)
                               (nl-llm-toolcall--harmony-xml-schema-union additional)))
             (value-name
              (cond (value-ref-name (concat sub-name "-value"))
                    ((or value-const-p value-enum value-union)
                     (concat sub-name "-value"))
                    ((and (equal value-schema "object")
                          (or value-properties
                              (plist-member additional :properties)
                              (and (plist-member additional :additionalProperties)
                                   (not (eq (plist-get additional :additionalProperties) t)))))
                     (concat sub-name "-value"))
                    ((and (equal value-schema "array") value-items)
                     (concat sub-name "-value"))
                    ((equal value-schema "array") "array")
                    ((and (equal value-schema "string")
                          (or value-pattern (> value-min-length 0)
                              (/= value-max-length 2147483647)))
                     (concat sub-name "-value"))
                    ((and (equal value-schema "string") (equal value-format "uuid"))
                     "uuid")
                    ((and (equal value-schema "string")
                          (member value-format '("date" "time" "date-time")))
                     (concat sub-name "-value"))
                    ((equal value-schema "integer")
                     (if (or (plist-member additional :minimum)
                             (plist-member additional :maximum))
                         (concat sub-name "-value")
                       "integer"))
                    ((equal value-schema "number") "number")
                    ((equal value-schema "boolean") "boolean")
                    ((equal value-schema "null") "null")
                    ((equal value-schema "string") "string")
                    ((eq additional t) "value")
                    (t "json-value"))))
        (if properties
            (let ((nl-llm-peg--grammar-definitions nil)
                  (nl-llm-peg--grammar-seen nil)
                  (keys (cl-loop for tail on properties by #'cddr
                                 collect (substring (symbol-name (car tail)) 1))))
              (save-match-data
                (nl-llm-peg--grammar-schema-not-strings keys key-name))
              (dolist (entry (reverse nl-llm-peg--grammar-definitions))
                (push (format "%s ::= %s\n" (car entry) (cddr entry)) rules)))
          (setq additional-key-name "string")
          (push "string" types))
        (when properties
          (setq additional-key-name key-name))
        (when value-ref-name
          (let ((reference
                 (nl-llm-toolcall--harmony-xml-ref-schema-rules additional quote)))
            (dolist (line (cadr reference)) (push line rules))
            (push (format "%s ::= %s\n" value-name (car reference)) rules)
            (setq types (append (nth 2 reference) types))))
        (push (cons "*" value-name) kv-rules)
        (let ((rule-name (concat name "-additional-kv")) (suffix 0))
          (while (cl-some (lambda (entry) (equal rule-name (car entry)))
                          kv-definitions)
            (setq rule-name (format "%s%d" (concat name "-additional-kv") suffix)
                  suffix (1+ suffix)))
          (setq kv-name-map
                (cons (cons "*" rule-name)
                      (cl-remove "*" kv-name-map :key #'car :test #'equal))))
        (setq optional-keys (append optional-keys (list "*")))
        (when value-schema (push value-schema types))
        (when (and (equal value-schema "string") value-pattern)
          (push (or (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                     value-pattern value-name quote)
                    (format "%s ::= string\n" value-name))
                rules))
        (when (and (equal value-schema "string") (null value-pattern)
                   (member value-format '("date" "time" "date-time" "uuid")))
          (let ((format-rules
                 (append
                  (when (member value-format '("date" "date-time"))
                    (list "date ::= [0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )\n"))
                  (when (member value-format '("time" "date-time"))
                    (list "time ::= ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )\n"))
                  (when (equal value-format "date-time")
                    (list "date-time ::= date \"T\" time\n"))
                  (cond ((equal value-format "uuid")
                         (list "uuid ::= \"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"\n"))
                        ((equal value-format "date")
                         (list "date-string ::= \"\\\"\" date \"\\\"\"\n"))
                        ((equal value-format "time")
                         (list "time-string ::= \"\\\"\" time \"\\\"\"\n"))
                        ((equal value-format "date-time")
                         (list "date-time-string ::= \"\\\"\" date-time \"\\\"\"\n"))))))
            (dolist (line format-rules)
              (unless (member line rules) (push line rules)))
            (when (not (equal value-format "uuid"))
              (push (format "%s ::= %s-string\n" value-name value-format) rules))))
        (when (and (equal value-schema "string") (null value-pattern)
                   (or (> value-min-length 0)
                       (/= value-max-length 2147483647)))
          (let* ((maximum (max value-min-length value-max-length))
                 (has-maximum (/= maximum 2147483647))
                 (repeat (cond ((= maximum 0) "")
                               ((and (= value-min-length 0) (= maximum 1)) "char?")
                               ((and (= value-min-length 1) (not has-maximum)) "char+")
                               ((and (= value-min-length 0) (not has-maximum)) "char*")
                               (t (format "char{%d,%s}" value-min-length
                                          (if has-maximum (number-to-string maximum) ""))))))
            (push (format "%s ::= %s %s %s\n" value-name
                          (funcall quote "\"") repeat (funcall quote "\"")) rules)))
        (when (and (equal value-schema "integer")
                   (or (plist-member additional :minimum)
                       (plist-member additional :maximum)))
          (push (format "%s ::= (%s)\n" value-name
                        (nl-llm-toolcall--harmony-xml-integer-range
                         (or value-minimum (- (expt 2 63)))
                         (or value-maximum (1- (expt 2 63)))))
                rules))
        (when (and (equal value-schema "object")
                   (or value-properties
                       (plist-member additional :properties)
                       (and (plist-member additional :additionalProperties)
                            (not (eq (plist-get additional :additionalProperties) t)))))
          (let ((nested (nl-llm-toolcall--harmony-xml-object-schema-rules
                         additional value-name quote)))
            (dolist (line (car nested)) (push line rules))
            (setq types (append (cdr nested) types))))
        (when (and (equal value-schema "array")
                   (nl-llm-toolcall--harmony-xml-tuple-items-p additional))
          (let ((nested
                 (nl-llm-toolcall--harmony-xml-nested-array-rules
                  additional value-name quote)))
            (dolist (line (car nested)) (push line rules))
            (setq types (append (cdr nested) types))))
        (when (and (equal value-schema "array") value-items
                   (not (nl-llm-toolcall--harmony-xml-tuple-items-p additional)))
          (let* ((item-value
                  (if (or value-item-const-p value-item-enum value-item-union
                          (and (equal value-item-type "integer")
                               (or (plist-member value-items :minimum)
                                   (plist-member value-items :maximum)))
                          (and (equal value-item-type "object") value-item-properties)
                          (and (equal value-item-type "array")
                               (plist-member value-items :items))
                          (and (equal value-item-type "string")
                               (or value-item-pattern (> value-item-min-length 0)
                                   (/= value-item-max-length 2147483647)))
                          (and (equal value-item-type "string")
                               (member value-item-format
                                       '("date" "time" "date-time"))))
                      (concat value-name "-item")
                    (cond ((and (equal value-item-type "object") value-item-properties)
                           (concat value-name "-item"))
                          ((and (equal value-item-type "array")
                                (plist-member value-items :items))
                           (concat value-name "-item"))
                          ((equal value-item-type "integer")
                           (if (or (plist-member value-items :minimum)
                                   (plist-member value-items :maximum))
                               (concat value-name "-item")
                             "integer"))
                          ((equal value-item-type "number") "number")
                          ((equal value-item-type "boolean") "boolean")
                          ((equal value-item-type "null") "null")
                          ((and (equal value-item-type "string")
                                (equal value-item-format "uuid")) "uuid")
                          ((and (equal value-item-type "string")
                                (member value-item-format
                                        '("date" "time" "date-time")))
                           (concat value-name "-item"))
                          ((equal value-item-type "string") "string")
                          (t "json-value"))))
                 (min-items (nl-llm-toolcall--harmony-xml-schema-count additional :minItems 0))
                 (max-items (max min-items
                                 (nl-llm-toolcall--harmony-xml-schema-count additional :maxItems 2147483647)))
                 (has-max (/= max-items 2147483647))
                 (separator (concat "(" (funcall quote ",") " space " item-value ")"))
                 (repeat-min (if (= min-items 0) 0 (1- min-items)))
                 (repeat-max (if (= max-items 0) 0
                               (if has-max (1- max-items) 2147483647)))
                 (repeat
                  (cond ((= repeat-max 0) "")
                        ((and (= repeat-min 0) (= repeat-max 1)) (concat separator "?"))
                        ((and (= repeat-min 1) (not has-max)) (concat separator "+"))
                        ((and (= repeat-min 0) (not has-max)) (concat separator "*"))
                        (t (format "%s{%d,%s}" separator repeat-min
                                   (if has-max (number-to-string repeat-max) "")))))
                 (items-rule
                  (cond ((= max-items 0) "")
                        ((and (= min-items 0) (= max-items 1)) (concat item-value "?"))
                        (t (let ((body (if (or (> min-items 0)
                                               (not (string-empty-p repeat)))
                                           (concat item-value " " repeat)
                                         item-value)))
                             (if (= min-items 0) (concat "(" body ")?") body))))))
            (when value-item-type (push value-item-type types))
            (when value-item-const-p
              (push (format "%s ::= %s\n" item-value
                            (funcall quote
                                     (nl-llm-toolcall--json-serialize-value value-item-const)))
                    rules))
            (when value-item-enum
              (push (format "%s ::= (%s)\n" item-value
                            (mapconcat (lambda (item)
                                         (funcall quote
                                                  (nl-llm-toolcall--json-serialize-value item)))
                                       value-item-enum " | "))
                    rules))
            (when value-item-union
              (let ((alternatives nil) (branch-rules nil))
                (cl-loop for branch in value-item-union for branch-index from 0 do
                         (let ((result
                                (nl-llm-toolcall--harmony-xml-union-branch
                                 branch (format "%s-%d" item-value branch-index) quote)))
                           (push (car result) alternatives)
                           (setq branch-rules (append branch-rules (cadr result))
                                 types (append (nth 2 result) types))))
                (push (format "%s ::= %s\n" item-value
                              (mapconcat #'identity (nreverse alternatives) " | "))
                      rules)
                (dolist (line branch-rules) (push line rules))))
            (when (and (equal value-item-type "integer")
                       (or (plist-member value-items :minimum)
                           (plist-member value-items :maximum)))
              (push (format "%s ::= (%s)\n" item-value
                            (nl-llm-toolcall--harmony-xml-integer-range
                             (or value-item-minimum (- (expt 2 63)))
                             (or value-item-maximum (1- (expt 2 63)))))
                    rules))
            (when (and (equal value-item-type "string") value-item-pattern)
              (push (or (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                         value-item-pattern item-value quote)
                        (format "%s ::= string\n" item-value))
                    rules))
            (when (and (equal value-item-type "string") (null value-item-pattern)
                       (member value-item-format '("date" "time" "date-time" "uuid")))
              (let ((format-rules
                     (append
                      (when (member value-item-format '("date" "date-time"))
                        (list "date ::= [0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )\n"))
                      (when (member value-item-format '("time" "date-time"))
                        (list "time ::= ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )\n"))
                      (when (equal value-item-format "date-time")
                        (list "date-time ::= date \"T\" time\n"))
                      (cond ((equal value-item-format "uuid")
                             (list "uuid ::= \"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"\n"))
                            ((equal value-item-format "date")
                             (list "date-string ::= \"\\\"\" date \"\\\"\"\n"))
                            ((equal value-item-format "time")
                             (list "time-string ::= \"\\\"\" time \"\\\"\"\n"))
                            ((equal value-item-format "date-time")
                             (list "date-time-string ::= \"\\\"\" date-time \"\\\"\"\n"))))))
                (dolist (line format-rules)
                  (unless (member line rules) (push line rules)))
                (unless (equal value-item-format "uuid")
                  (push (format "%s ::= %s-string\n" item-value value-item-format) rules))))
            (when (and (equal value-item-type "string") (null value-item-pattern)
                       (or (> value-item-min-length 0)
                           (/= value-item-max-length 2147483647)))
              (let* ((maximum (max value-item-min-length value-item-max-length))
                     (has-maximum (/= maximum 2147483647))
                     (repeat (cond ((= maximum 0) "")
                                   ((and (= value-item-min-length 0) (= maximum 1)) "char?")
                                   ((and (= value-item-min-length 1) (not has-maximum)) "char+")
                                   ((and (= value-item-min-length 0) (not has-maximum)) "char*")
                                   (t (format "char{%d,%s}" value-item-min-length
                                              (if has-maximum (number-to-string maximum) ""))))))
                (push (format "%s ::= %s %s %s\n" item-value
                              (funcall quote "\"") repeat (funcall quote "\"")) rules)))
            (when (and (equal value-item-type "object") value-item-properties)
              (let ((nested (nl-llm-toolcall--harmony-xml-object-schema-rules
                             value-items item-value quote)))
                (dolist (line (car nested)) (push line rules))
                (setq types (append (cdr nested) types))))
            (when (and (equal value-item-type "array")
                       (plist-member value-items :items))
              (let ((nested (nl-llm-toolcall--harmony-xml-nested-array-rules
                             value-items item-value quote)))
                (dolist (line (car nested)) (push line rules))
                (setq types (append (cdr nested) types))))
            (push (format "%s ::= %s space %s space %s\n"
                          value-name (funcall quote "[") items-rule (funcall quote "]"))
                  rules)))
        (when (and (equal value-schema "array") (null value-items))
          (dolist (type '("object" "array" "string" "number" "boolean" "null"))
            (push type types))
          (push "object ::= \"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"\n" rules)
          (push "array ::= \"[\" space ( value (\",\" space value)* )? space \"]\"\n" rules)
          (push "value ::= object | array | string | number | boolean | null\n" rules))
        (when value-const-p
          (push (format "%s ::= %s\n" value-name
                        (funcall quote
                                 (nl-llm-toolcall--json-serialize-value value-const)))
                rules))
        (when value-enum
          (push (format "%s ::= (%s)\n" value-name
                        (mapconcat (lambda (item)
                                     (funcall quote
                                              (nl-llm-toolcall--json-serialize-value item)))
                                   value-enum " | "))
                rules))
        (when value-union
          (let ((alternatives nil) (branch-rules nil))
            (cl-loop for branch in value-union for branch-index from 0 do
                     (let ((result
                            (nl-llm-toolcall--harmony-xml-union-branch
                             branch (format "%s-%d" value-name branch-index) quote)))
                       (push (car result) alternatives)
                       (setq branch-rules (append branch-rules (cadr result))
                             types (append (nth 2 result) types))))
            (push (format "%s ::= %s\n" value-name
                          (mapconcat #'identity (nreverse alternatives) " | "))
                  rules)
            (dolist (line branch-rules) (push line rules))))))
    (cl-labels
        ((kv-name (key)
           (or (cdr (assoc key kv-name-map))
               (if (equal key "*")
                   (concat name "-additional-kv")
                 (format "%s-%s-kv" name key))))
         (optional-reference (keys first-is-optional)
           (let* ((key (car keys))
                  (kv (kv-name key))
                  (comma (concat "( " (funcall quote ",") " space " kv " )"))
                  (reference (if first-is-optional
                                 (concat comma (if (equal key "*") "*" "?"))
                               (if (equal key "*")
                                   (concat kv " " comma "*") kv))))
             (if (cdr keys)
                 (let ((rest (format "%s-%s-rest" name key)))
                   (push (format "%s ::= %s\n" rest
                                 (optional-reference (cdr keys) t)) rules)
                   (concat reference " " rest))
               reference))))
      (let ((alternatives
             (cl-loop for tail on optional-keys
                      collect (optional-reference tail nil))))
        (setq rules
              (append rules
             (list (cond
                     (open-empty (format "%s ::= object\n" name))
                     (closed-empty
                      (format "%s ::= %s space %s\n"
                              name (funcall quote "{") (funcall quote "}")))
                     (t
                              (concat name " ::= " (funcall quote "{") " space "
                                      (mapconcat #'kv-name required-keys
                                                 (concat " " (funcall quote ",") " space "))
                                      (if optional-keys
                                          (concat " ("
                                                  (if required-keys
                                                      (concat " " (funcall quote ",")
                                                              " space ( ") "")
                                                  (mapconcat #'identity alternatives " | ")
                                                  (if required-keys " )" "") " )?")
                                        "")
                                      " space " (funcall quote "}") "\n")))))))
      (dolist (entry kv-definitions)
        (push (format "%s ::= %s space %s space %s\n"
                      (car entry) (funcall quote (concat "\"" (nth 1 entry) "\""))
                      (funcall quote ":") (nth 2 entry))
              rules))
      (let ((additional-rule (assoc "*" kv-rules)))
        (when additional-rule
          (push (format "%s ::= %s %s space %s\n"
                        (kv-name "*")
                        (or additional-key-name (concat name "-additional-k"))
                        (funcall quote ":") (cdr additional-rule))
                rules))))
    (cons (sort (delete-dups (nreverse rules)) #'string<) (delete-dups types))))

(defun nl-llm-toolcall--harmony-xml-expand-local-refs (schema root &optional visited)
  "Expand acyclic local JSON Schema references in SCHEMA against ROOT."
  (cl-labels
      ((walk-list (items scope seen)
         (if (vectorp items)
             (vconcat (mapcar (lambda (item) (walk item scope seen))
                              (append items nil)))
           (mapcar (lambda (item) (walk item scope seen)) items)))
       (walk (node scope seen)
         (if (not (and (listp node) (keywordp (car node))))
             node
           (let* ((scope (if (or (plist-member node :$defs)
                                (plist-member node :definitions))
                            node scope))
                  (ref (plist-get node :$ref))
                  (target (and (stringp ref) (not (member ref seen))
                               (or (nl-llm-toolcall--minimax-schema-pointer scope ref)
                                   (nl-llm-toolcall--minimax-schema-pointer node ref)))))
             (if (stringp ref)
                 (let* ((fragment (if (string-match "#" ref)
                                      (substring ref (1+ (match-beginning 0))) ref))
                        (rule-name (concat "ref"
                                           (replace-regexp-in-string
                                            "[^A-Za-z0-9-]+" "-" fragment))))
                   (list :nl-llm-toolcall-ref-name rule-name
                         :nl-llm-toolcall-ref-schema
                         (and target (walk target scope (cons ref seen)))))
               (let (result)
                 (cl-loop for tail on node by #'cddr
                          for key = (car tail)
                          for value = (cadr tail)
                          do (setq result
                                   (append result
                                           (list key
                                                 (cond
                                                  ((eq key :properties)
                                                   (cl-loop for props on value by #'cddr
                                                            append
                                                            (list (car props)
                                                                  (walk (cadr props) scope seen))))
                                                  ((memq key '(:items :additionalProperties))
                                                   (if (and (eq key :items)
                                                            (or (vectorp value)
                                                                (and (listp value)
                                                                     (not (keywordp (car value))))))
                                                       (walk-list value scope seen)
                                                     (walk value scope seen)))
                                                  ((memq key '(:allOf :anyOf :oneOf :prefixItems))
                                                   (walk-list value scope seen))
                                                  (t value))))))
                 (when (and (plist-member result :prefixItems)
                            (not (plist-member result :items)))
                   (setq result (plist-put result :items
                                           (plist-get result :prefixItems))))
                 result))))))
    (save-match-data (walk schema root visited))))

(defun nl-llm-toolcall--harmony-xml-validate-enum-array
    (schemas keyword path depth root references)
  "Validate schema array SCHEMAS under KEYWORD at JSON pointer PATH."
  (let ((values (if (and (vectorp schemas) (not (stringp schemas)))
                    (append schemas nil) schemas)))
    (when (and (listp values) (not (keywordp (car values)))
               (consp values))
      (cl-loop for child in values for index from 0 do
               (nl-llm-toolcall--harmony-xml-validate-enums
                child (format "%s/%s/%d" path keyword index)
                (1+ depth) root references)))))

(defun nl-llm-toolcall--harmony-xml-validate-enums
    (schema &optional path depth root references)
  "Reject invalid enum arrays reached while building SCHEMA at PATH.
Follow b13726 schema-node precedence so shadowed keywords remain ignored."
  (setq path (or path "#") depth (or depth 0) root (or root schema))
  (when (and (consp schema) (< depth 64))
    (when (or (plist-member schema :$defs) (plist-member schema :definitions))
      (setq root schema))
    (let ((type (plist-get schema :type))
          (properties-p (plist-member schema :properties)))
      (cond
       ((plist-member schema :$ref)
        (let ((reference (plist-get schema :$ref)))
          (when (and (stringp reference) (not (member reference references)))
            (nl-llm-toolcall--harmony-xml-validate-enums
             (nl-llm-peg--grammar-schema-ref-target root reference path)
             reference (1+ depth) root (cons reference references)))))
       ((and (not properties-p)
             (or (plist-member schema :oneOf) (plist-member schema :anyOf)))
        (let* ((key (if (plist-member schema :oneOf) :oneOf :anyOf))
               (path-key (substring (symbol-name key) 1)))
          (let ((children (plist-get schema key)))
            (unless (or (and (listp children) (not (keywordp (car children))))
                        (and (vectorp children) (not (stringp children))))
              (error "JSON schema error at %s/%s: must be an array of schemas"
                     path path-key))
            (when (= (length children) 0)
              (error "JSON schema error at %s/%s: must not be empty" path path-key)))
          (nl-llm-toolcall--harmony-xml-validate-enum-array
           (plist-get schema key) path-key path depth root references)))
       ((and (plist-member schema :type)
             (not (stringp type)) (or (listp type) (vectorp type)))
        (let ((types (if (vectorp type) (append type nil) type)))
          (unless types
            (error "JSON schema error at %s: type must not be empty" path))
          (catch 'nl-llm-toolcall-stop-schema-type
            (cl-loop for child-type in types for index from 0 do
                     (nl-llm-toolcall--harmony-xml-validate-enums
                      (plist-put (copy-sequence schema) :type child-type)
                      (format "%s/type/%d" path index)
                      (1+ depth) root references)))))
       ((plist-member schema :const) nil)
       ((plist-member schema :enum)
        (let ((enum (plist-get schema :enum)))
          (unless (or (and (consp enum) (listp enum))
                      (and (vectorp enum) (not (stringp enum)) (> (length enum) 0)))
            (error "JSON schema error at %s: enum must be a non-empty array" path))))
       ((and type (not (stringp type)))
        (error "JSON schema error at %s: type must be a string or an array of strings"
               path))
       (t
        (let* ((type-name (or type ""))
               (has-properties
                (or properties-p
                    (and (plist-member schema :additionalProperties)
                         (not (eq (plist-get schema :additionalProperties) t))))))
          (cond
           ((or (equal type-name "") (equal type-name "object"))
            (if (or has-properties
                    (and (equal type-name "object")
                         (plist-member schema :allOf)))
                (if (and (not has-properties) (plist-member schema :allOf))
                    (nl-llm-toolcall--harmony-xml-validate-enum-array
                     (plist-get schema :allOf) "allOf" path depth root references)
                  (let ((members (plist-get schema :properties))
                        (additional (plist-get schema :additionalProperties)))
                    (when (and (consp members) (keywordp (car members)))
                      (cl-loop for (key child) on members by #'cddr do
                               (nl-llm-toolcall--harmony-xml-validate-enums
                                child (concat path "/properties/"
                                              (replace-regexp-in-string
                                               "~" "~0"
                                               (replace-regexp-in-string
                                                "/" "~1"
                                                (substring (symbol-name key) 1) t t)
                                               t t))
                                (1+ depth) root references)))
                    (when (consp additional)
                      (nl-llm-toolcall--harmony-xml-validate-enums
                       additional (concat path "/additionalProperties")
                       (1+ depth) root references))))
              (progn
                (when (plist-member schema :allOf)
                  (nl-llm-toolcall--harmony-xml-validate-enum-array
                   (plist-get schema :allOf) "allOf" path depth root references))
                (when (or (plist-member schema :items) (plist-member schema :prefixItems))
                  (let* ((key (if (plist-member schema :items) :items :prefixItems))
                         (items (plist-get schema key))
                         (item-path (concat path "/" (substring (symbol-name key) 1))))
                    (if (and (listp items) (not (keywordp (car items))))
                        (cl-loop for child in items for index from 0 do
                                 (nl-llm-toolcall--harmony-xml-validate-enums
                                  child (format "%s/%d" item-path index)
                                  (1+ depth) root references))
                      (when (consp items)
                        (nl-llm-toolcall--harmony-xml-validate-enums
                         items item-path (1+ depth) root references))))))))
           ((equal type-name "string")
            (when (plist-member schema :allOf)
              (nl-llm-toolcall--harmony-xml-validate-enum-array
               (plist-get schema :allOf) "allOf" path depth root references)))
           ((equal type-name "array")
            (when (or (plist-member schema :items) (plist-member schema :prefixItems))
              (let* ((key (if (plist-member schema :items) :items :prefixItems))
                     (items (plist-get schema key))
                     (item-path (concat path "/" (substring (symbol-name key) 1))))
                (if (and (listp items) (not (keywordp (car items))))
                    (cl-loop for child in items for index from 0 do
                             (nl-llm-toolcall--harmony-xml-validate-enums
                              child (format "%s/%d" item-path index)
                              (1+ depth) root references))
                  (when (consp items)
                    (nl-llm-toolcall--harmony-xml-validate-enums
                     items item-path (1+ depth) root references)))))))))))))

(defun nl-llm-toolcall--harmony-xml-parameter-rules (parser quote)
  "Build typed Harmony XML parameter rules for PARSER with QUOTE."
  (let* ((selected (nl-llm-toolcall--selected-name
                    (nl-llm-toolcall-parser-tool-choice parser)))
         (parameters
          (progn
            (dolist (tool (nl-llm-toolcall-parser-tools parser))
              (when (or (null selected)
                        (equal selected (nl-llm-toolcall--declared-name tool)))
                (nl-llm-toolcall--harmony-xml-validate-enums
                 (nl-llm-toolcall--schema-for
                  parser (nl-llm-toolcall--declared-name tool)))))
            (cl-loop for tool in (nl-llm-toolcall-parser-tools parser)
                     when (or (null selected)
                              (equal selected (nl-llm-toolcall--declared-name tool)))
                     append (let* ((schema (nl-llm-toolcall--schema-for
                                            parser (nl-llm-toolcall--declared-name tool)))
                                   (schema (nl-llm-toolcall--harmony-xml-expand-local-refs
                                            schema schema))
                                   (schema (nl-llm-toolcall--harmony-xml-unwrapping-allof schema))
                                   (properties (and (listp schema)
                                                    (plist-get schema :properties))))
                              (cl-loop for (key child) on properties by #'cddr
                                       collect
                                       (let* ((key-name (substring (symbol-name key) 1))
                                              (child
                                               (nl-llm-toolcall--harmony-xml-unwrapping-allof
                                                child)))
                                         (when (eq child :false)
                                           (error "JSON schema error at #/properties/%s: false schema is not supported"
                                                  key-name))
                                         (cons key-name child)))))))
         (rules nil)
         (names nil)
         (types nil)
         (formats nil)
         (index 0))
    (dolist (parameter parameters)
      (let* ((name (car parameter))
             (schema (nl-llm-toolcall--harmony-xml-unwrapping-allof (cdr parameter)))
             (ref-name (plist-get schema :nl-llm-toolcall-ref-name))
             (type (plist-get schema :type))
             (const-p (plist-member schema :const))
             (const-value (plist-get schema :const))
             (enum (plist-get schema :enum))
             (union (nl-llm-toolcall--harmony-xml-schema-union schema))
             (properties (plist-get schema :properties))
             (items (nl-llm-toolcall--harmony-xml-unwrapping-allof
                     (plist-get schema :items)))
             (tuple-items (nl-llm-toolcall--harmony-xml-tuple-items-p schema))
             (format-type (plist-get schema :format))
             (pattern (plist-get schema :pattern))
             (schema-path (format "#/properties/%s" name))
             (min-length (nl-llm-toolcall--harmony-xml-schema-count
                          schema :minLength 0 schema-path))
             (max-length (nl-llm-toolcall--harmony-xml-schema-count
                          schema :maxLength 2147483647 schema-path))
             (value
              (cond
               (ref-name (format "harmony-xml-parameter-value-%d" index))
               (const-p (format "harmony-xml-parameter-value-%d" index))
               ((or enum union) (format "harmony-xml-parameter-value-%d" index))
               ((and (equal type "string") pattern)
                (format "harmony-xml-parameter-value-%d" index))
               ((and (equal type "string") (equal format-type "uuid")) "uuid")
               ((or (equal type "object")
                    (and (equal type "array")
                         (or (plist-member schema :items)
                             (nl-llm-toolcall--harmony-xml-tuple-items-p schema)))
                    (and (equal type "string")
                         (member format-type '("date" "time" "date-time" "uuid")))
                    (and (equal type "string")
                         (or (> min-length 0) (/= max-length 2147483647)))
                    )
                (format "harmony-xml-parameter-value-%d" index))
               ((equal type "integer")
                (if (or (plist-member schema :minimum) (plist-member schema :maximum))
                    (format "harmony-xml-parameter-value-%d" index)
                  "integer"))
               ((equal type "number") "number")
               ((equal type "boolean") "boolean")
               ((equal type "null") "null")
               ((equal type "string") "string")
               ((equal type "object") "object")
               ((equal type "array") "json-value")
               (t "( json-value | [^<]+ )"))))
        (nl-llm-toolcall--harmony-xml-validate-string-schema schema schema-path)
        (when (and type (or (not (equal type "string")) pattern (null format-type)))
          (push type types))
        (when (and format-type (null pattern)) (push format-type formats))
        (dolist (branch union)
          (when (plist-get branch :type) (push (plist-get branch :type) types)))
        (push (format "harmony-xml-parameter-%d" index) names)
        (when ref-name
          (let ((reference
                 (nl-llm-toolcall--harmony-xml-ref-schema-rules schema quote)))
            (dolist (line (cadr reference)) (push line rules))
            (push (format "%s ::= %s\n" value (car reference)) rules)
            (setq types (append (nth 2 reference) types))))
        (when const-p
          (push (format "%s ::= %s\n" value
                        (funcall quote
                                 (nl-llm-toolcall--json-serialize-value const-value)))
                rules))
        (when (and enum (not const-p))
          (push (format "%s ::= (%s)\n" value
                        (mapconcat (lambda (item)
                                     (funcall quote
                                              (nl-llm-toolcall--json-serialize-value item)))
                                   enum " | ")) rules))
        (when union
          (let ((alternatives nil) (branch-rules nil))
            (cl-loop for branch in union for branch-index from 0 do
                     (let* ((branch-name (format "%s-%d" value branch-index))
                            (result
                             (nl-llm-toolcall--harmony-xml-union-branch
                              branch branch-name quote)))
                       (push (car result) alternatives)
                       (setq branch-rules (append branch-rules (cadr result))
                             types (append (nth 2 result) types))))
            (push (format "%s ::= %s\n" value
                          (mapconcat #'identity (nreverse alternatives) " | "))
                  rules)
            (dolist (line branch-rules) (push line rules))))
        (when (and (equal type "array") tuple-items)
          (let ((nested (nl-llm-toolcall--harmony-xml-nested-array-rules
                         schema value quote schema-path)))
            (dolist (line (car nested)) (push line rules))
            (setq types (append (cdr nested) types))))
        (when (and (equal type "integer")
                   (or (plist-member schema :minimum) (plist-member schema :maximum)))
          (push (format "%s ::= (%s)\n" value
                        (nl-llm-toolcall--harmony-xml-integer-range
                         (or (plist-get schema :minimum) (- (expt 2 63)))
                         (or (plist-get schema :maximum) (1- (expt 2 63)))))
                rules))
        (when (and (equal type "array") items (not tuple-items))
          (let* ((item-type (plist-get items :type))
                 (item-ref-name (plist-get items :nl-llm-toolcall-ref-name))
                 (item-const-p (plist-member items :const))
                 (item-const (plist-get items :const))
                 (item-enum (plist-get items :enum))
                 (item-union (nl-llm-toolcall--harmony-xml-schema-union items))
                 (item-properties (plist-get items :properties))
                 (item-items (plist-get items :items))
                 (item-pattern (plist-get items :pattern))
                 (item-format (plist-get items :format))
                 (item-min-length (nl-llm-toolcall--harmony-xml-schema-count items :minLength 0))
                 (item-max-length (nl-llm-toolcall--harmony-xml-schema-count items :maxLength 2147483647))
                 (item-minimum (plist-get items :minimum))
                 (item-maximum (plist-get items :maximum))
                 (item-value (cond (item-ref-name (format "%s-item" value))
                                   ((or item-const-p item-enum item-union
                                        (and (equal item-type "object")
                                             (or item-properties
                                                 (and
                                                  (plist-member items
                                                                :additionalProperties)
                                                  (not (eq (plist-get items
                                                                     :additionalProperties)
                                                           t)))))
                                        (and (equal item-type "array") item-items))
                                    (format "%s-item" value))
                                   ((and (equal item-type "string")
                                         (or item-pattern
                                             (member item-format '("date" "time" "date-time"))
                                             (> item-min-length 0)
                                             (/= item-max-length 2147483647)))
                                    (format "%s-item" value))
                                   ((and (equal item-type "string")
                                         (equal item-format "uuid")) "uuid")
                                   ((equal item-type "integer")
                                    (if (or (plist-member items :minimum)
                                            (plist-member items :maximum))
                                        (format "%s-item" value)
                                      "integer"))
                                   ((equal item-type "number") "number")
                                   ((equal item-type "boolean") "boolean")
                                   ((equal item-type "null") "null")
                                   ((equal item-type "string") "string")
                                   ((equal item-type "object") "object")
                                   (t "json-value")))
                 (min-items (nl-llm-toolcall--harmony-xml-schema-count
                             schema :minItems 0 schema-path))
                 (max-items (max min-items
                                 (nl-llm-toolcall--harmony-xml-schema-count
                                  schema :maxItems 2147483647 schema-path)))
                 (has-max (/= max-items 2147483647))
                 (separator (concat "(" (funcall quote ",") " space " item-value ")"))
                 (repeat-min (if (= min-items 0) 0 (1- min-items)))
                 (repeat-max (if (= max-items 0) 0
                               (if has-max (1- max-items) 2147483647)))
                 (repeat (cond ((= repeat-max 0) "")
                               ((and (= repeat-min 0) (= repeat-max 1)) (concat separator "?"))
                               ((and (= repeat-min 1) (not has-max)) (concat separator "+"))
                               ((and (= repeat-min 0) (not has-max)) (concat separator "*"))
                               (t (format "%s{%d,%s}" separator repeat-min
                                          (if has-max (number-to-string repeat-max) "")))))
                 (items-rule
                  (cond ((= max-items 0) "")
                        ((and (= min-items 0) (= max-items 1)) (concat item-value "?"))
                        (t (let ((body (if (or (> min-items 0)
                                               (not (string-empty-p repeat)))
                                           (concat item-value " " repeat)
                                         item-value)))
                             (if (= min-items 0) (concat "(" body ")?") body))))))
            (when item-type (push item-type types))
            (when item-ref-name
              (let ((reference
                     (nl-llm-toolcall--harmony-xml-ref-schema-rules items quote)))
                (dolist (line (cadr reference)) (push line rules))
                (push (format "%s ::= %s\n" item-value (car reference)) rules)
                (setq types (append (nth 2 reference) types))))
            (when item-const-p
              (push (format "%s ::= %s\n" item-value
                            (funcall quote (nl-llm-toolcall--json-serialize-value item-const)))
                    rules))
            (when item-enum
              (push (format "%s ::= (%s)\n" item-value
                            (mapconcat (lambda (item)
                                         (funcall quote
                                                  (nl-llm-toolcall--json-serialize-value item)))
                                       item-enum " | ")) rules))
            (when item-union
              (let ((alternatives nil) (branch-rules nil))
                (cl-loop for branch in item-union for branch-index from 0 do
                         (let ((result (nl-llm-toolcall--harmony-xml-union-branch
                                        branch (format "%s-%d" item-value branch-index) quote)))
                           (push (car result) alternatives)
                           (setq branch-rules (append branch-rules (cadr result))
                                 types (append (nth 2 result) types))))
                (push (format "%s ::= %s\n" item-value
                              (mapconcat #'identity (nreverse alternatives) " | "))
                      rules)
                (dolist (line branch-rules) (push line rules))))
            (when (and (equal item-type "integer")
                       (or (plist-member items :minimum) (plist-member items :maximum)))
              (push (format "%s ::= (%s)\n" item-value
                            (nl-llm-toolcall--harmony-xml-integer-range
                             (or item-minimum (- (expt 2 63)))
                             (or item-maximum (1- (expt 2 63)))))
                    rules))
            (when (and (equal item-type "object")
                       (or item-properties
                           (and (plist-member items :additionalProperties)
                                (not (eq (plist-get items :additionalProperties) t)))))
              (let ((item-rules
                     (nl-llm-toolcall--harmony-xml-object-schema-rules
                      items item-value quote)))
                (dolist (line (car item-rules)) (push line rules))
                (setq types (append (cdr item-rules) types))))
            (when (and (equal item-type "array") item-items)
              (let ((item-rules
                     (nl-llm-toolcall--harmony-xml-nested-array-rules
                      items item-value quote)))
                (dolist (line (car item-rules)) (push line rules))
                (setq types (append (cdr item-rules) types))))
            (when (and (equal item-type "string") item-pattern)
              (push (or (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                         item-pattern item-value quote)
                        (format "%s ::= string\n" item-value)) rules))
            (when (and (equal item-type "string") (null item-pattern)
                       (member item-format '("date" "time" "date-time" "uuid")))
              (push item-format formats)
              (unless (equal item-format "uuid")
                (push (format "%s ::= %s-string\n" item-value item-format) rules)))
            (when (and (equal item-type "string") (null item-pattern)
                       (or (> item-min-length 0) (/= item-max-length 2147483647)))
              (let* ((maximum (max item-min-length item-max-length))
                     (has-maximum (/= maximum 2147483647))
                     (repeat (cond ((= maximum 0) "")
                                   ((and (= item-min-length 0) (= maximum 1)) "char?")
                                   ((and (= item-min-length 1) (not has-maximum)) "char+")
                                   ((and (= item-min-length 0) (not has-maximum)) "char*")
                                   (t (format "char{%d,%s}" item-min-length
                                              (if has-maximum (number-to-string maximum) ""))))))
                (push (format "%s ::= %s %s %s\n" item-value (funcall quote "\"")
                              repeat (funcall quote "\"")) rules)))
            (setq rules
                  (append rules
                          (list (format "%s ::= %s space %s space %s\n"
                                        value (funcall quote "[") items-rule
                                        (funcall quote "]")))))
            (let ((space-rule "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n"))
              (unless (member space-rule rules) (push space-rule rules)))))
        (when (and (equal type "string") (null pattern)
                   (or (> min-length 0) (/= max-length 2147483647)))
          (let* ((max-length (max min-length max-length))
                 (has-max (/= max-length 2147483647))
                 (repeat (cond ((= max-length 0) "")
                               ((and (= min-length 0) (= max-length 1)) "char?")
                               ((and (= min-length 1) (not has-max)) "char+")
                               ((and (= min-length 0) (not has-max)) "char*")
                               (t (format "char{%d,%s}" min-length
                                          (if has-max (number-to-string max-length) ""))))))
            (push (format "%s ::= %s %s %s\n" value (funcall quote "\"")
                          repeat (funcall quote "\"")) rules)))
        (when (and (equal type "string")
                   (null pattern)
                   (member format-type '("date" "time" "date-time" "uuid")))
          (unless (equal format-type "uuid")
            (push (format "%s ::= %s-string\n" value format-type) rules)))
        (when (and (equal type "string") pattern)
          (let ((pattern-rule
                 (nl-llm-toolcall--harmony-xml-simple-pattern-rule pattern value quote)))
            (push (or pattern-rule (format "%s ::= string\n" value)) rules)))
        (when (equal type "object")
          (if (or properties (plist-member schema :additionalProperties))
              (let ((object-rules
                     (nl-llm-toolcall--harmony-xml-object-schema-rules
                      schema value quote schema-path)))
                (dolist (line (car object-rules)) (push line rules))
                (setq types (append (cdr object-rules) types)))
            (push (format "%s ::= object\n" value) rules)))
        (push (format "harmony-xml-parameter-%d ::= %s %s %s %s ( %s | %s )\n"
                      index (funcall quote "<rfl:parameter name=\"")
                      (funcall quote name) (funcall quote ">\n")
                      value (funcall quote "\n</rfl:parameter>") (funcall quote "\n")) rules)
        (setq index (1+ index))))
    (when parameters
      (concat "harmony-xml-parameter ::= " (mapconcat #'identity (nreverse names) " | ") "\n"
              (apply #'concat (nreverse rules))
              (if (member "boolean" types)
                  "boolean ::= (\"true\" | \"false\")\n" "")
              (if (member "null" types)
                  "null ::= \"null\"\n" "")
              (if (member "integer" types)
                  "integer ::= (\"-\"? integral-part)\nintegral-part ::= [0] | [1-9] [0-9]{0,15}\n"
                "")
              (if (member "number" types)
                  (concat
                   (unless (member "integer" types)
                     "integral-part ::= [0] | [1-9] [0-9]{0,15}\n")
                   "decimal-part ::= [0-9]{1,16}\n"
                   "number ::= (\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?\n")
                "")
              (if (member "string" types)
                  (concat
                   "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})\n"
                   "string ::= \"\\\"\" char* \"\\\"\"\n")
                "")
              (concat
               (if (or (member "uuid" formats) (member "uuid" types))
                   "uuid ::= \"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"\n"
                 "")
               (if (or (member "date" formats) (member "date-time" formats)
                       (member "date" types) (member "date-time" types))
                   (concat "date ::= [0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) "
                           "\"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )\n") "")
               (if (or (member "time" formats) (member "date-time" formats)
                       (member "time" types) (member "date-time" types))
                   (concat "time ::= ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" "
                           "[0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) "
                           "( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )\n") "")
               (if (or (member "date-time" formats) (member "date-time" types))
                   "date-time ::= date \"T\" time\n" "")
               (if (or (member "date" formats) (member "date" types))
                   "date-string ::= \"\\\"\" date \"\\\"\"\n" "")
               (if (or (member "time" formats) (member "time" types))
                   "time-string ::= \"\\\"\" time \"\\\"\"\n" "")
               (if (or (member "date-time" formats) (member "date-time" types))
                   "date-time-string ::= \"\\\"\" date-time \"\\\"\"\n" ""))))))

(defun nl-llm-toolcall--json-grammar ()
  "Return shared rules for JSON tool arguments."
  (concat
   "json-value ::= object | array | string | number | \"true\" | \"false\" | \"null\"\n"
   "object ::= \"{\" ws (string ws \":\" ws json-value (ws \",\" ws string ws \":\" ws json-value)*)? ws \"}\"\n"
   "array ::= \"[\" ws (json-value (ws \",\" ws json-value)*)? ws \"]\"\n"
   "string ::= \"\\\"\" ([^\"\\\\] | \"\\\\\" [\"\\\\/bfnrt\"] | \"\\\\u\" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])* \"\\\"\"\n"
   "number ::= \"-\"? [0-9]+ (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n"
   "ws ::= [ \\t\\n\\r]*\n"))

(defun nl-llm-toolcall--gbnf-literal (text)
  "Quote TEXT as a GBNF string literal."
  (json-serialize text))

(defun nl-llm-toolcall--minimax-grammar-rules (parser quote)
  "Return recursive MiniMax XML argument rules for PARSER using QUOTE."
  (let ((names
         (cl-labels ((collect (schema)
                       (when schema
                         (let ((properties (plist-get schema :properties)))
                           (append
                            (cl-loop for (key child) on properties by #'cddr
                                     append (cons (substring (symbol-name key) 1)
                                                  (collect child)))
                            (collect (plist-get schema :items)))))))
           (delete-dups
            (cl-loop for name in (nl-llm-toolcall--grammar-names parser)
                     append (collect (nl-llm-toolcall--schema-for parser name)))))))
    (setq names (or names (nl-llm-toolcall--grammar-parameter-names parser)))
    (concat
   "minimax-invoke ::= " (funcall quote "]<]minimax[>[<invoke name=\"")
   " name " (funcall quote "\">") " ws minimax-args ws "
   (funcall quote "]<]minimax[>[</invoke>") "\n"
   "minimax-args ::= minimax-arg*\n"
   "minimax-arg ::= "
   (mapconcat (lambda (index) (format "minimax-param-%d" index))
              (number-sequence 0 (1- (length names))) " | ") "\n"
   (cl-loop for name in names for index from 0
            concat (format "minimax-param-%d ::= %s minimax-value %s\n"
                           index
                           (funcall quote (concat "]<]minimax[>[<" name ">"))
                           (funcall quote (concat "]<]minimax[>[</" name ">"))))
   "minimax-value ::= minimax-text | minimax-object | minimax-array\n"
   "minimax-text ::= [^\\]] minimax-text | \"]\" [^<] minimax-text | \"\"\n"
   "minimax-object ::= minimax-arg*\n"
   "minimax-array ::= (" (funcall quote "]<]minimax[>[<item>")
   " minimax-value " (funcall quote "]<]minimax[>[</item>") ")*\n")))

(defun nl-llm-toolcall--gemma4-required-schema-rules (schema quote)
  "Return GBNF rules for SCHEMA's required object and array shapes."
  (let ((serial 0) rules ref-rules)
    (cl-labels
        ((resolve-ref (ref)
           (when (and (stringp ref) (string-prefix-p "#/" ref))
             (let ((value schema))
               (dolist (raw (split-string (substring ref 2) "/"))
                 (let* ((part (replace-regexp-in-string
                               "~0" "~"
                               (replace-regexp-in-string "~1" "/" raw t t) t t))
                        (key (intern (concat ":" part))))
                   (setq value
                         (cond ((hash-table-p value) (gethash part value))
                               ((and (listp value) (keywordp (car value)))
                                (plist-get value key))
                               ((and (listp value) (stringp (caar value)))
                                (cdr (assoc part value)))
                               ((and (listp value) (not (keywordp (car value)))
                                     (string-match-p "\\`[0-9]+\\'" part)
                                     (< (string-to-number part) (length value)))
                                (nth (string-to-number part) value))
                               ((and (vectorp value) (string-match-p "\\`[0-9]+\\'" part)
                                     (< (string-to-number part) (length value)))
                                (aref value (string-to-number part)))
                               (t nil)))))
               value)))
         (shaped (node)
           (let* ((type (plist-get node :type))
                  (all-of (plist-get node :allOf))
                  (has-properties
                   (or (memq :properties node)
                       (and (memq :additionalProperties node)
                            (not (eq (plist-get node :additionalProperties) t))))))
             (cond
              ((plist-get node :$ref) t)
              ((and (or (plist-get node :oneOf) (plist-get node :anyOf))
                    (not (memq :properties node)))
               (cl-some #'shaped (or (plist-get node :oneOf)
                                     (plist-get node :anyOf))))
              ((equal type "array") t)
              ((equal type "object")
               (if (and (not has-properties) (memq :allOf node))
                   (and (= (length all-of) 1) (shaped (car all-of)))
                 t))
              ((equal type "string")
               (and (memq :allOf node) (= (length all-of) 1)
                    (shaped (car all-of))))
              ((null type)
               (cond (has-properties t)
                     ((memq :allOf node)
                      (and (= (length all-of) 1) (shaped (car all-of))))
                     ((or (memq :items node) (memq :prefixItems node)) t)))
              (t nil))))
         (visit-alternatives (children)
           (if (not (cl-some #'shaped children))
               "gemma4-value"
             (if (= (length children) 1)
                 (visit (car children))
               (let* ((name (format "gemma4-required-%d" serial))
                      (index serial) alternatives loose)
                 (setq serial (1+ serial))
                 (dolist (child children)
                   (if (shaped child)
                       (push (visit child) alternatives)
                     (setq loose t)))
                 (when loose (push "gemma4-value" alternatives))
                 (push (format "%s ::= ( %s )\n" name
                               (mapconcat #'identity (nreverse alternatives) " | ")) rules)
                 (format "gemma4-required-%d" index)))))
         (visit (node)
           (let* ((type (plist-get node :type))
                  (properties (plist-get node :properties))
                  (items (plist-get node :items))
                  (tuple-items
                   (if (memq :items node) items (plist-get node :prefixItems)))
                  (tuple-p
                   (if (memq :items node)
                       (and (listp items) (not (keywordp (car items))))
                     (memq :prefixItems node)))
                  (item-schema
                   (if (memq :items node) items (plist-get node :prefixItems)))
                  (required (plist-get node :required))
                  (additional (plist-get node :additionalProperties))
                  (has-properties
                   (or (memq :properties node)
                       (and (memq :additionalProperties node)
                            (not (eq additional t)))))
                  (all-of (plist-get node :allOf))
                  (type-alternatives
                   (and (listp type) (not (stringp type))
                        (mapcar (lambda (variant)
                                  (plist-put (copy-tree node) :type variant)) type))))
             (cond
              ((plist-get node :$ref)
               (let* ((ref (plist-get node :$ref))
                      (known (assoc ref ref-rules)))
                 (if known (cdr known)
                   (let* ((name (format "gemma4-ref-%d" serial))
                          (target (resolve-ref ref)))
                     (setq serial (1+ serial))
                     (if (not target) "gemma4-value"
                       (push (cons ref name) ref-rules)
                       (push (format "%s ::= %s\n" name (visit target)) rules)
                       name)))))
              ((and (or (plist-get node :oneOf) (plist-get node :anyOf))
                    (not (memq :properties node)))
               (visit-alternatives (or (plist-get node :oneOf)
                                       (plist-get node :anyOf))))
              (type-alternatives
               (visit-alternatives type-alternatives))
              ((and (memq :allOf node)
                    (or (null type)
                        (and (equal type "object") (not has-properties))
                        (equal type "string")))
               (if (= (length all-of) 1)
                   (visit (car all-of))
                 "gemma4-value"))
              ((and (or (equal type "array")
                        (and (null type)
                             (or (memq :items node) (memq :prefixItems node))))
                    tuple-p)
               (let* ((name (format "gemma4-required-%d" serial))
                      (index serial))
                 (setq serial (1+ serial))
                 (let* ((items (mapcar #'visit tuple-items))
                        (body (mapconcat #'identity items
                                         (concat " " (funcall quote ",") " "))))
                   (push (format "%s ::= %s\n" name
                                 (concat (funcall quote "[") " ws " body " ws "
                                         (funcall quote "]")))
                         rules)
                   (format "gemma4-required-%d" index))))
              ((or (equal type "object") (and (null type) has-properties))
               (let* ((name (format "gemma4-required-%d" serial))
                      (index serial))
                 (setq serial (1+ serial))
                 (let* ((fields
                         (cl-loop for (key child) on properties by #'cddr
                                  for property = (substring (symbol-name key) 1)
                                  collect (list property (visit child)
                                                (member property required))))
                        (fields (sort fields
                                      (lambda (left right)
                                        (string-lessp (downcase (car left))
                                                      (downcase (car right)))))))
                   (if (null fields)
                       (if (and additional (not (eq additional :false)))
                           "gemma4-dict"
                         (push (format "%s ::= %s\n" name
                                       (concat (funcall quote "{") " ws "
                                               (funcall quote "}"))) rules))
                     (let* ((rest
                             (and additional (not (eq additional :false))
                                  (concat " (ws " (funcall quote ",")
                                          " ws gemma4-dict-kv)*")))
                            (first
                             (and rest
                                  (concat "( gemma4-dict-kv" rest " )?")))
                            (position (1- (length fields)))
                            (first-rule nil))
                       (dolist (field (reverse fields))
                         (let* ((property (car field))
                                (value (cadr field))
                                (required-p (caddr field))
                                (identifier
                                 (string-match-p
                                  "\\`[A-Za-z_][A-Za-z0-9_]*\\'" property))
                                (forms
                                 (if identifier (list (concat property ":"))
                                   (append
                                    (and (> (length property) 0)
                                         (not (string-match-p "[:}]" property))
                                         (not (memq (aref property 0) '(?' ?\" ?<)))
                                         (list (concat property ":")))
                                    (list (concat "<|\\\"|>" property "<|\\\"|>:"))
                                    (and (not (string-match-p "'" property))
                                         (list (concat "'" property "':")))
                                    (and (not (string-match-p "\\\"" property))
                                         (list (concat "\\\"" property "\\\":"))))))
                                (key (mapconcat quote forms " | "))
                                (member-rule (concat "( " key " ) ws " value))
                                (tail rest)
                                (joined (if tail (concat member-rule " " tail)
                                          member-rule))
                                (first-next
                                 (if required-p joined
                                   (if first
                                       (concat "( " joined " | " first " )")
                                     (concat "( " joined " )?"))))
                                (rest-next
                                 (if required-p
                                     (concat "(ws " (funcall quote ",")
                                             " ws " member-rule ")" (or tail ""))
                                   (concat "( (ws " (funcall quote ",") " ws "
                                           member-rule " )? )" (or tail "")))))
                           (if (> position 0)
                               (let ((rest-name (format "%s-rest-%d" name position)))
                                 (push (format "%s ::= %s\n" rest-name rest-next) rules)
                                 (setq rest rest-name))
                             (setq first-rule first-next))
                           (setq first first-next position (1- position))))
                       (push (format "%s ::= %s\n" name
                                     (concat (funcall quote "{") " ws " first-rule
                                             " ws " (funcall quote "}"))) rules)))
                 (format "gemma4-required-%d" index))))
              ((or (equal type "array")
                   (and (null type) (or (memq :items node) (memq :prefixItems node))))
               (let* ((name (format "gemma4-required-%d" serial))
                      (index serial)
                      (child (if (and item-schema (shaped item-schema))
                                 (visit item-schema) "gemma4-value")))
                 (setq serial (1+ serial))
                 (push (format "%s ::= %s\n" name
                               (concat (funcall quote "[") " ws ( " child
                                       " (ws " (funcall quote ",") " ws " child ")* )? ws "
                                       (funcall quote "]")))
                       rules)
                 (format "gemma4-required-%d" index)))
              (t "gemma4-value")))))
      (let ((root (visit schema)))
        (concat "gemma4-arguments ::= " root "\n"
                (mapconcat #'identity (nreverse rules) ""))))))

(defun nl-llm-toolcall-grammar (parser)
  "Return GBNF that requires one call in PARSER's format.
Declared tools constrain the name rule.  Without declarations, TOOL is a
placeholder name.  Gemma required object and array schemas shape its argument
rule."
  (let* ((format (nl-llm-toolcall-parser-format parser))
         (choice (nl-llm-toolcall-parser-tool-choice parser))
         (names (nl-llm-toolcall--grammar-names parser))
         (parameter-names (nl-llm-toolcall--grammar-parameter-names parser))
         (dsml-prefix (concat "<｜DSML｜"
                              (if (eq format 'deepseek-dsml-v41) " " "")))
         (quote #'nl-llm-toolcall--gbnf-literal)
         (name-rule (mapconcat quote names " | "))
         (gemma-tool
          (let ((selected (nl-llm-toolcall--selected-name choice)))
            (if selected
                (cl-find-if (lambda (tool)
                              (equal selected (nl-llm-toolcall--declared-name tool)))
                            (nl-llm-toolcall-parser-tools parser))
              (and (= (length (nl-llm-toolcall-parser-tools parser)) 1)
                   (car (nl-llm-toolcall-parser-tools parser))))))
         (gemma-schema-rules
          (and (eq format 'gemma4) gemma-tool
               (nl-llm-toolcall--gemma4-required-schema-rules
                (nl-llm-toolcall--schema-for
                 parser (nl-llm-toolcall--declared-name gemma-tool)) quote)))
         (gemma-argument-rule (if (and gemma-schema-rules
                                       (not (string-empty-p gemma-schema-rules)))
                                  "gemma4-arguments" "gemma4-dict"))
         (root (pcase format
                 ('dsml (concat (funcall quote "<｜DSML｜function_calls>")
                                " dsml-invoke+ "
                                (funcall quote "</｜DSML｜function_calls>")))
                 ('deepseek-dsml (concat (funcall quote "<｜DSML｜function_calls>")
                                         " dsml-invoke+ "
                                         (funcall quote "</｜DSML｜function_calls>")))
                 ('deepseek-dsml-v4 (concat (funcall quote "<｜DSML｜tool_calls>")
                                            " dsml-invoke+ "
                                            (funcall quote "</｜DSML｜tool_calls>")))
                 ('deepseek-dsml-v41 (concat (funcall quote "<｜DSML｜ calls>")
                                             " dsml-invoke+ "
                                             (funcall quote "</｜DSML｜ calls>")))
                 ('gemma4 (concat (funcall quote "<|tool_call>call:") " name "
                                  " " gemma-argument-rule " " (funcall quote "<tool_call|>")))
                 ((or 'command7 'cohere2moe) (concat (funcall quote "<|START_ACTION|>")
                                    " command7-array "
                                    (funcall quote "<|END_ACTION|>")))
                 ('functionary-v3-2 (concat "( name " (funcall quote "\\n") " object )+"))
                 ('harmony-xml "harmony-xml-tool-call+")
                 ('muse (concat "muse-invoke"
                                (if (nl-llm-toolcall-parser-parallel-tool-calls parser)
                                    (concat " (" (funcall quote "<|eom|><|start|>assistant")
                                            " muse-invoke)*") "")))
                 ('olala (concat (funcall quote "<|channel_start|>tools<|content|><toolcalls>")
                                 " " (if (nl-llm-toolcall-parser-parallel-tool-calls parser)
                                         "olala-call+" "olala-call") " "
                                 (funcall quote "</toolcalls><|channel_end|>")))
                 ('minimax-m3 (concat (funcall quote "]<]minimax[>[<tool_call>") " ws "
                                       (if (nl-llm-toolcall-parser-parallel-tool-calls parser)
                                           "minimax-invoke+" "minimax-invoke")
                                       " ws "
                                       (funcall quote "]<]minimax[>[</tool_call>")))
                 ('cohere-markdown (concat (funcall quote "Action:") " ws "
                                           (funcall quote "```json") " ws cohere-array ws "
                                           (funcall quote "```")))
                 ('llm-jp-harmony
                  (if (nl-llm-toolcall-parser-parallel-tool-calls parser)
                      (concat "llm-jp-tool-call ( " (funcall quote "<|end|>")
                              " llm-jp-tool-call )*")
                    "llm-jp-tool-call"))
                 ('harmony (concat "( "
                                   (funcall quote "<|assistant to=") " name "
                                   (funcall quote "|>") " arguments "
                                   (funcall quote "<|call|>") " | "
                                   "gpt-oss-role | gpt-oss-channel )"))
                 ('tagged (concat (funcall quote "<tool_call><function=") " name "
                                  (funcall quote ">") " arguments "
                                  (funcall quote "</function></tool_call>")))
                 ('minicpm5 (concat (funcall quote "<function name=\"") " name "
                                    (funcall quote "\">") " minicpm-params "
                                    (funcall quote "</function>")))
                 ('gigachat-v3 (concat (funcall quote "assistant<|role_sep|>\n")
                                       " content "
                                       (funcall quote "<|message_sep|>\n\nfunction call<|role_sep|>\n")
                                       " object"))
                 ('apertus (concat (funcall quote "<|tools_prefix|>[")
                                   " apertus-call (ws " (funcall quote ",")
                                   " ws apertus-call)* ws " (funcall quote "]")
                                   " " (funcall quote "<|tools_suffix|>") "?"))
                 ('k2-horizon (concat (funcall quote "<ifm|tool_calls>") " ws (k2-call | k2-json-call)+ ws "
                                     (funcall quote "</ifm|tool_calls>") "\n"
                                     "k2-call ::= " (funcall quote "<ifm|tool_call>") " name "
                                     (funcall quote "\n") " k2-arg* "
                                     (funcall quote "</ifm|tool_call>") "\n"
                                     "k2-arg ::= " (funcall quote "<ifm|arg_key>") " parameter-name "
                                     (funcall quote "</ifm|arg_key>") " ws "
                                     (funcall quote "<ifm|arg_value>") " json-value "
                                     (funcall quote "</ifm|arg_value>") "\n"
                                     "k2-json-call ::= " (funcall quote "<ifm|tool_call>{")
                                     (funcall quote "\\\"name\\\":\\\"") " name "
                                     (funcall quote "\\\",\\\"arguments\\\":")
                                     " object " (funcall quote "}</ifm|tool_call>") "\n"))
                 ('kimi-k3 (concat (funcall quote "<|open|>tools<|sep|>") " "
                                  (funcall quote "<|open|>call tool=\\\"") " name "
                                  (funcall quote "\\\" index=\\\"") " [0-9]+ "
                                  (funcall quote "\\\"<|sep|>") " json-value* "
                                  (funcall quote "<|close|>call<|sep|>") " "
                                  (funcall quote "<|close|>tools<|sep|>")))
                 ('ling3 (concat "content? " (funcall quote "<tool_call>") " name "
                                 " ([\\t\\n] " (funcall quote "<arg_key>") " parameter-name "
                                 (funcall quote "</arg_key>") " [\\t\\n] "
                                 (funcall quote "<arg_value>") " json-value "
                                 (funcall quote "</arg_value>") ")* "
                                 (funcall quote "</tool_call>")))
                 ('inkling (concat "name? " (funcall quote "<|content_invoke_tool_json|>")
                                   " object " (funcall quote "<|end_message|>")))
                 ('qwen3 (concat (funcall quote "<tool_call>") " json-call "
                                (funcall quote "</tool_call>")))
                 ('qwen3-coder (concat (funcall quote "<tool_call><function=") " name "
                                      (funcall quote ">") " qwen3-args "
                                      (funcall quote "</function></tool_call>")))
                 ('lfm2 (concat (funcall quote "<|tool_call_start|>")
                                " lfm2-list "
                                (funcall quote "<|tool_call_end|>")))
                 ('kimi-k2 (concat (funcall quote "<|tool_calls_section_begin|>")
                                   "? kimi-call+ "
                                   (funcall quote "<|tool_calls_section_end|>") "?"))
                 ('python (concat "name " (funcall quote "(") " py-args "
                                  (funcall quote ")")))
                 ((or 'json 'generic)
                  (concat (funcall quote "{\"name\":") (funcall quote "\"")
                                " name " (funcall quote "\"")
                                (funcall quote ",\"arguments\":") " arguments "
                                (funcall quote "}")))
                 ('marked-json
                  (concat (funcall quote "[TOOL_CALLS]") " ( "
                          (funcall quote "[") " ws object (ws " (funcall quote ",")
                          " ws object)* ws " (funcall quote "]") " | name "
                          (funcall quote "[ARGS]") " arguments )"))
                 (_ nil))))
    (if (or (null root) (memq choice '(:none none))) ""
      (concat "root ::= " root "\nname ::= " name-rule "\n"
              (if (eq format 'minimax-m3)
                  (nl-llm-toolcall--minimax-grammar-rules parser quote) "")
              (if (eq format 'harmony-xml)
                  (concat
                   "harmony-xml-tool-call ::= " (funcall quote "<|start|>assistant to=")
                   " name " (funcall quote "<|channel|>analysis <|constrain|>xml<|message|>")
                   " harmony-xml-parameter* ( "
                   (mapconcat quote '("<|end|>" "<|call|>" "<|return|>" "<|endoftext|>" "<|im_end|>"
                                    "<|fim_pad|>" "<|repo_name|>" "<|file_sep|>") " | ")
                   " )?\n"
                   (or (nl-llm-toolcall--harmony-xml-parameter-rules parser quote)
                       (concat
                        "harmony-xml-parameter ::= " (funcall quote "<rfl:parameter name=\"")
                        (if parameter-names " parameter-name " " [^\\\"\\n<]+ ")
                        (funcall quote ">\n") " ( json-value | [^<]+ ) "
                        (funcall quote "\n</rfl:parameter>") "\n"
                        (if parameter-names
                            (concat "parameter-name ::= " (mapconcat quote parameter-names " | ") "\n")
                          ""))))
                "")
              (if (eq format 'muse)
                  (concat
                   "muse-invoke ::= " (funcall quote " to=")
                   " name " (funcall quote "<|message|><atem:function_calls>")
                   " ws " (if (nl-llm-toolcall-parser-parallel-tool-calls parser)
                              "muse-tool-call+" "muse-tool-call") " ws "
                   (funcall quote "</atem:function_calls>") "\n"
                   "muse-tool-call ::= " (funcall quote "<atem:invoke name=\"")
                   " name " (funcall quote "\">") " ws muse-parameter* "
                   (funcall quote "</atem:invoke>") "\n"
                   "muse-parameter ::= " (funcall quote "<atem:parameter name=\"")
                   " parameter-name " (funcall quote "\">") " json-value "
                   (funcall quote "</atem:parameter>") "\n"
                   "parameter-name ::= " (mapconcat quote parameter-names " | ") "\n") "")
              (if (eq format 'llm-jp-harmony)
                  (concat
                   "llm-jp-tool-call ::= ( llm-jp-role-call | llm-jp-channel-call )\n"
                   "llm-jp-role-call ::= " (funcall quote "<|start|>") " ws "
                   (funcall quote "assistant to=functions.") " name "
                   (funcall quote "<|channel|>") " ws llm-jp-channel llm-jp-constraint "
                   (funcall quote "<|message|>") " ws object\n"
                   "llm-jp-channel-call ::= " (funcall quote "<|start|>") " ws "
                   (funcall quote "assistant") (funcall quote "<|channel|>")
                   " ws llm-jp-channel ws " (funcall quote "to=functions.") " name "
                   "llm-jp-constraint " (funcall quote "<|message|>") " ws object\n"
                   "llm-jp-channel ::= " (funcall quote "analysis") " | "
                   (funcall quote "commentary") "\n"
                   "llm-jp-constraint ::= (ws (" (funcall quote "<|constrain|>")
                   " ws)? [A-Za-z0-9_-]+)?\n") "")
              (if (eq format 'inkling)
                  (concat "inkling-call ::= name? " (funcall quote "<|content_invoke_tool_json|>")
                          " object " (funcall quote "<|end_message|>") "\n")
                (if (eq format 'apertus)
                  (concat "apertus-call ::= " (funcall quote "{") " name "
                          (funcall quote ":") " object " (funcall quote "}\n"))
                (if (eq format 'minicpm5)
                  (concat "minicpm-params ::= minicpm-param*\n"
                          "minicpm-param ::= " (funcall quote "<param name=\"")
                          " parameter-name " (funcall quote "\">")
                          " (json-value | string) " (funcall quote "</param>") "\n"
                          "parameter-name ::= " (mapconcat quote parameter-names " | ") "\n")
                (if (memq format '(dsml deepseek-dsml deepseek-dsml-v4 deepseek-dsml-v41))
                  (concat
                   "dsml-invoke ::= " (funcall quote (concat dsml-prefix "invoke name=\""))
                   " name " (funcall quote "\">") " dsml-parameter* "
                   (funcall quote (concat "</" dsml-prefix "invoke>")) "\n"
                   "dsml-parameter ::= " (funcall quote (concat dsml-prefix "parameter name=\""))
                   " parameter-name " (funcall quote "\" string=\"")
                   " (" (funcall quote "true") " | " (funcall quote "false") ")"
                   (funcall quote "\">") " json-value "
                   (funcall quote (concat "</" dsml-prefix "parameter>")) "\n"
                   "parameter-name ::= " (mapconcat quote parameter-names " | ") "\n")
                (if (memq format '(harmony llm-jp-harmony))
                    (concat "gpt-oss-role ::= " (funcall quote "<|start|>assistant to=functions.")
                            " name " (funcall quote "<|channel|>")
                            " (" (funcall quote "analysis") " | "
                            (funcall quote "commentary") ") " (funcall quote "<|message|>")
                            " object\ngpt-oss-channel ::= " (funcall quote "<|channel|>")
                            " (" (funcall quote "analysis") " | "
                            (funcall quote "commentary") ") " (funcall quote " to=functions.")
                            " name " (funcall quote "<|message|>") " object\n")
                (if (eq format 'kimi-k2)
                    (concat
                     "kimi-call ::= " (funcall quote "<|tool_call_begin|>functions.")
                     " name " (funcall quote ":") " [0-9]+ "
                     (funcall quote "<|tool_call_argument_begin|>") " object "
                     (funcall quote "<|tool_call_end|>") "?\n")
                  (if (eq format 'lfm2)
                    (concat "lfm2-list ::= " (funcall quote "[") " ws lfm2-call"
                            " (ws " (funcall quote ",") " ws lfm2-call)* ws "
                            (funcall quote "]") "\n"
                            "lfm2-call ::= name " (funcall quote "(")
                            " lfm2-args " (funcall quote ")") "\n"
                            "lfm2-args ::= (identifier " (funcall quote "=")
                            " json-value (ws " (funcall quote ",") " ws identifier "
                            (funcall quote "=") " json-value)*)?\n"
                            "identifier ::= [a-zA-Z_] [a-zA-Z0-9_.]*\n")
                  (if (eq format 'python)
                  "py-args ::= json-value*\nidentifier ::= [a-zA-Z_] [a-zA-Z0-9_]*\n"
                (if (memq format '(command7 cohere2moe))
                    (concat "command7-array ::= \"[\" ws command7-call (ws \",\" ws command7-call)* ws \"]\"\n"
                            "command7-call ::= \"{\" ws \"\\\"tool_call_id\\\"\" ws \":\" ws string ws \",\" ws \"\\\"tool_name\\\"\" ws \":\" ws \"\\\"\" name \"\\\"\" ws \",\" ws \"\\\"parameters\\\"\" ws \":\" ws json-value ws \"}\"\n")
                  (if (eq format 'cohere-markdown)
                    (concat "cohere-array ::= \"[\" ws cohere-call (ws \",\" ws cohere-call)* ws \"]\"\n"
                            "cohere-call ::= \"{\" ws \"\\\"tool_name\\\"\" ws \":\" ws \"\\\"\" name \"\\\"\" ws \",\" ws \"\\\"parameters\\\"\" ws \":\" ws object ws \"}\"\n")
                  (if (eq format 'qwen3)
                    (concat "json-call ::= " (funcall quote "{\"name\":")
                            (funcall quote "\"") " name " (funcall quote "\"")
                            (funcall quote ",\"arguments\":") " object "
                            (funcall quote "}") "\n")
                  (if (eq format 'qwen3-coder)
                    (concat "qwen3-args ::= parameter*\nparameter ::= "
                            (funcall quote "<parameter=") " parameter-name "
                            (funcall quote ">") " json-value "
                            (funcall quote "</parameter>") "\nparameter-name ::= "
                            (mapconcat quote parameter-names " | ") "\n")
                    "arguments ::= object\n"))))))))))))
              (nl-llm-toolcall--json-grammar)
              (or gemma-schema-rules "")
              "gemma4-dict ::= \"{\" ws (gemma4-key ws \":\" ws gemma4-value (ws \",\" ws gemma4-key ws \":\" ws gemma4-value)*)? ws \"}\"\n"
              "gemma4-key ::= gemma4-string | \"\\\"\" [^\\\"]+ \"\\\"\" | \"'\" [^']+ \"'\" | [^:}, \\t\\n]+\n"
              "gemma4-value ::= gemma4-string | gemma4-dict | gemma4-array | number | \"true\" | \"false\" | \"null\"\n"
              "gemma4-array ::= \"[\" ws (gemma4-value (ws \",\" ws gemma4-value)*)? ws \"]\"\n"
              "gemma4-string ::= \"<|\\\"|>\" [^<]* \"<|\\\"|>\"\n"))))

(defun nl-llm-toolcall--delta-string (old new)
  (if (and (<= (length old) (length new))
           (string= old (substring new 0 (length old))))
      (substring new (length old))
    new))

(defun nl-llm-toolcall--json-serialize-value (value)
  "Serialize parser plist/list VALUE as compact JSON, preserving list arrays."
  (cl-labels ((convert (item)
                (cond ((and (listp item) (keywordp (car item)))
                       (let ((object (make-hash-table :test 'equal)))
                         (while item
                           (puthash (substring (symbol-name (pop item)) 1)
                                    (convert (pop item)) object))
                         object))
                      ((and (listp item) item) (vconcat (mapcar #'convert item)))
                      ((eq item :false) :false)
                      ((null item) :null)
                      (t item))))
    (json-serialize (convert value))))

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
                     (nl-llm-toolcall--json-serialize-value
                      (or (plist-get call :arguments) (make-hash-table)))))
             (old-args (if (and old (stringp (plist-get old :arguments)))
                           (plist-get old :arguments)
                         (if old (nl-llm-toolcall--json-serialize-value
                                  (or (plist-get old :arguments) (make-hash-table))) ""))))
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
