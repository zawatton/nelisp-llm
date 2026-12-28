;;; nl-llm-grammar.el --- grammar constrained generation -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)

(cl-defstruct (nl-llm-grammar--grammar
               (:constructor nl-llm-grammar--make-grammar))
  literal)

(cl-defstruct (nl-llm-grammar--state
               (:constructor nl-llm-grammar--make-state))
  grammar index pending)

(defun nl-llm-grammar--decode-literal (text)
  "Decode grammar literal TEXT and return its characters."
  (let ((index 0) result)
    (while (< index (length text))
      (let ((char (aref text index)))
        (if (/= char ?\\)
            (progn (push char result) (setq index (1+ index)))
          (when (>= (1+ index) (length text))
            (error "Incomplete grammar escape"))
          (let ((escape (aref text (1+ index))))
            (cond
             ((memq escape '(?t ?r ?n))
              (push (cdr (assq escape '((?t . 9) (?r . 13) (?n . 10)))) result)
              (setq index (+ index 2)))
             ((memq escape '(?\\ ?\" ?\[ ?\] ?-))
              (push escape result)
              (setq index (+ index 2)))
             ((memq escape '(?x ?u ?U))
              (let* ((digits (cdr (assq escape '((?x . 2) (?u . 4) (?U . 8)))) )
                     (end (+ index 2 digits)))
                (when (> end (length text)) (error "Incomplete hex escape"))
                (let ((value (string-to-number (substring text (+ index 2) end) 16)))
                  (when (or (> value #x10ffff)
                            (and (>= value #xd800) (<= value #xdfff)))
                    (error "Invalid Unicode scalar"))
                  (push value result))
                (setq index end)))
             (t (error "Unknown grammar escape: \\%c" escape)))))))
    (nreverse result)))

;;;###autoload
(defun nl-llm-grammar-parse (string &optional root)
  "Parse the literal grammar STRING, selecting ROOT when supplied.

This first parser stage accepts a single rule whose body is one quoted
literal.  Subsequent grammar forms are rejected with an error."
  (unless (stringp string) (error "Grammar must be a string"))
  (let ((regexp "\\(?:\\`\\|\n\\)[ \t]*\\([A-Za-z0-9-]+\\)[ \t]*::=[ \t]*\"\\(\\(?:\\\\.\\|[^\"\\n]\\)*\\)\"[ \t]*\\(?:#.*\\)?[ \t\r\n]*\\'")
        name literal)
    (unless (string-match regexp string)
      (error "Unsupported or malformed grammar"))
    (setq name (match-string 1 string)
          literal (match-string 2 string))
    (when (and root (not (equal root name)))
      (error "Unknown grammar root: %s" root))
    (nl-llm-grammar--make-grammar
     :literal (vconcat (nl-llm-grammar--decode-literal literal)))))

(defun nl-llm-grammar-start (grammar)
  "Create an initial matching state for GRAMMAR."
  (unless (nl-llm-grammar--grammar-p grammar)
    (error "Not a parsed grammar"))
  (nl-llm-grammar--make-state :grammar grammar :index 0 :pending ""))

(defun nl-llm-grammar--utf8-decode (bytes)
  "Return (CHARS . PENDING) for unibyte UTF-8 BYTES.
Signal an error for malformed UTF-8."
  (unless (and (stringp bytes) (not (multibyte-string-p bytes)))
    (error "Grammar pieces must be unibyte UTF-8 strings"))
  (let ((index 0) (length (length bytes)) chars pending)
    (while (and (< index length) (not pending))
      (let* ((first (aref bytes index))
             (need (cond ((< first #x80) 0)
                         ((and (>= first #xc2) (<= first #xdf)) 1)
                         ((and (>= first #xe0) (<= first #xef)) 2)
                         ((and (>= first #xf0) (<= first #xf4)) 3)
                         (t (error "Malformed UTF-8 lead byte")))))
        (if (> (+ index need) (1- length))
            (setq pending (substring bytes index))
          (let ((value (logand first (cond ((= need 0) #x7f)
                                           ((= need 1) #x1f)
                                           ((= need 2) #x0f)
                                           (t #x07)))))
            (dotimes (offset need)
              (let ((byte (aref bytes (+ index offset 1))))
                (unless (and (>= byte #x80) (<= byte #xbf))
                  (error "Malformed UTF-8 continuation byte"))
                (setq value (+ (ash value 6) (logand byte #x3f)))))
            (when (or (and (= need 2) (< value #x800))
                      (and (= need 3) (< value #x10000))
                      (> value #x10ffff)
                      (and (>= value #xd800) (<= value #xdfff)))
              (error "Invalid UTF-8 scalar"))
            (push value chars)
            (setq index (+ index need 1))))))
    (cons (nreverse chars) pending)))

(defun nl-llm-grammar-accept (state piece)
  "Return a new state after accepting unibyte UTF-8 PIECE in STATE."
  (unless (nl-llm-grammar--state-p state) (error "Not a grammar state"))
  (let* ((raw (concat (nl-llm-grammar--state-pending state) piece))
         (decoded (nl-llm-grammar--utf8-decode raw))
         (chars (car decoded))
         (pending (cdr decoded))
         (grammar (nl-llm-grammar--state-grammar state))
         (literal (nl-llm-grammar--grammar-literal grammar))
         (index (nl-llm-grammar--state-index state)))
    (dolist (char chars)
      (unless (and (< index (length literal)) (= char (aref literal index)))
        (error "Piece is not accepted by grammar"))
      (setq index (1+ index)))
    (when (and pending
               (or (>= index (length literal))
                   (not (string-prefix-p
                         pending
                         (let ((encoded (encode-coding-string
                                         (char-to-string (aref literal index))
                                         'utf-8 t)))
                           encoded)))))
      (error "Incomplete UTF-8 cannot complete grammar character"))
    (nl-llm-grammar--make-state :grammar grammar :index index
                                :pending (or pending ""))))

(defun nl-llm-grammar-allowed (state pieces)
  "Return a bool-vector showing which PIECES can follow STATE."
  (unless (and (vectorp pieces) (not (stringp pieces)))
    (error "PIECES must be a vector"))
  (let ((allowed (make-bool-vector (length pieces) nil))
        (index 0))
    (while (< index (length pieces))
      (condition-case nil
          (progn (nl-llm-grammar-accept state (aref pieces index))
                 (aset allowed index t))
        (error nil))
      (setq index (1+ index)))
    allowed))

(defun nl-llm-grammar-done-p (state)
  "Return non-nil when STATE has accepted the complete grammar."
  (and (nl-llm-grammar--state-p state)
       (string-empty-p (nl-llm-grammar--state-pending state))
       (= (nl-llm-grammar--state-index state)
          (length (nl-llm-grammar--grammar-literal
                   (nl-llm-grammar--state-grammar state))))))

(provide 'nl-llm-grammar)
;;; nl-llm-grammar.el ends here
