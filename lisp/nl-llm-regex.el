;;; nl-llm-regex.el --- Regular expression subset for JSON Schema -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)

(defun nl-llm-regex--quote (text)
  "Quote TEXT as a GBNF string literal."
  (let ((index 0) (length (length text)) (result ""))
    (while (< index length)
      (let ((character (aref text index)))
        (setq result
              (concat result
                      (cond
                       ((and (= character ?\\) (< (1+ index) length)
                             (= (aref text (1+ index)) ?-)) "\\-")
                       ((= character ?\\) "\\\\")
                       ((= character ?\") "\\\"")
                       (t (char-to-string character))))
              index (if (and (= character ?\\) (< (1+ index) length)
                             (= (aref text (1+ index)) ?-))
                        (+ index 2) (1+ index)))))
    (concat "\"" result "\"")))

(defun nl-llm-regex--close-group (text start)
  "Return the matching close position in TEXT starting at START."
  (let ((index start) (depth 1) (class nil) (escaped nil))
    (while (and (< index (length text)) (> depth 0))
      (let ((character (aref text index)))
        (cond
         (escaped (setq escaped nil))
         ((= character ?\\) (setq escaped t))
         ((and class (= character ?\])) (setq class nil))
         ((and (not class) (= character ?\[)) (setq class t))
         ((not class)
          (cond ((= character ?\() (setq depth (1+ depth)))
                ((= character ?\)) (setq depth (1- depth)))))))
      (setq index (1+ index)))
    (when (> depth 0) (error "Unbalanced regexp group"))
    (1- index)))

(defun nl-llm-regex--top-alternative-p (text)
  "Return non-nil when TEXT has a top-level alternation."
  (let ((index 0) (depth 0) (class nil) (escaped nil) found)
    (while (and (< index (length text)) (not found))
      (let ((character (aref text index)))
        (cond
         (escaped (setq escaped nil))
         ((= character ?\\) (setq escaped t))
         ((and class (= character ?\])) (setq class nil))
         ((and (not class) (= character ?\[)) (setq class t))
         ((not class)
          (cond ((= character ?\() (setq depth (1+ depth)))
                ((= character ?\)) (setq depth (1- depth)))
                ((and (= character ?|) (= depth 0)) (setq found t))))))
      (setq index (1+ index)))
    found))

(defun nl-llm-regex--fragment (source extras name)
  "Convert SOURCE to GBNF and append auxiliary rules to EXTRAS."
  (let ((index 0) (length (length source)) (literal "") (sequence nil)
        (alternatives nil))
    (cl-labels
        ((flush ()
           (unless (equal literal "")
             (push (nl-llm-regex--quote literal) sequence)
             (setq literal "")))
         (append-atom (atom)
           (flush)
           (push atom sequence))
         (finish ()
           (flush)
           (mapconcat #'identity (nreverse sequence) " ")))
      (while (< index length)
        (let ((character (aref source index)))
          (cond
           ((= character ?|)
            (push (finish) alternatives)
            (setq sequence nil index (1+ index)))
           ((= character ?\()
            (let* ((noncapture (and (< (1+ index) length)
                                    (= (aref source (1+ index)) ??)))
                   (open (+ index (if noncapture 3 1)))
                   (close (nl-llm-regex--close-group source (1+ index)))
                   (nested (substring source open close)))
              (when (and noncapture (not (= (aref source (+ index 2)) ?:)))
                (error "Unsupported group syntax"))
              (setq index (1+ close))
                 (let ((nested-body (nl-llm-regex--fragment nested extras name)))
                (append-atom
                 (if (nl-llm-regex--top-alternative-p nested)
                     nested-body
                   (concat "(" nested-body ")"))))))
           ((= character ?\[)
            (flush)
            (let ((end (1+ index)) (closed nil))
              (while (and (< end length) (not closed))
                (cond
                 ((= (aref source end) ?\\)
                  (when (= (1+ end) length)
                    (error "Unsupported trailing escape in regexp class"))
                  (setq end (+ end 2)))
                 ((= (aref source end) ?\]) (setq closed t))
                 (t (setq end (1+ end)))))
              (unless closed (error "Unclosed regexp class"))
              (push (substring source index (1+ end)) sequence)
              (setq index (1+ end))))
           ((= character ?.)
            (flush)
            (unless (assoc "dot" (car extras))
              (push (cons "dot" "[^\\x0A\\x0D]") (car extras)))
            (push "dot" sequence)
            (setq index (1+ index)))
           ((= character ?\\)
            (when (>= (1+ index) length) (error "Trailing regexp escape"))
            (let ((escaped (aref source (1+ index))))
              (when (memq escaped '(?d ?D ?s ?S ?w ?W))
                (error "Unsupported regexp shorthand"))
              (setq literal (concat literal (if (= escaped ?-)
                                                "\\-" (char-to-string escaped)))
                    index (+ index 2))))
           ((memq character '(?* ?+ ?? ?{))
            (if (not (equal literal ""))
                (let ((prefix (substring literal 0 -1))
                      (last (substring literal -1)))
                  (when (not (equal prefix ""))
                    (push (nl-llm-regex--quote prefix) sequence))
                  (push (nl-llm-regex--quote last) sequence)
                  (setq literal ""))
              (flush))
            (unless sequence (error "Nothing to repeat"))
            (let ((modifier (char-to-string character)))
              (setq index (1+ index))
              (when (= character ?{)
                (let ((end (string-match "}" source index)))
                  (unless end (error "Bad regexp repetition"))
                  (let ((bounds (substring source index end)))
                    (unless (string-match-p "," bounds)
                      (setq bounds (concat bounds "," bounds)))
                    (setq modifier (concat "{" bounds "}")))
                  (setq
                        index (1+ end))))
              (when (and (= character ?{)
                         (string-prefix-p "[" (car sequence)))
                (let* ((class (car sequence))
                       (existing (rassoc class (car extras)))
                       (rule-name (or (car existing)
                                      (format "%s-%d" name
                                              (1+ (cl-count-if
                                                   (lambda (rule)
                                                     (string-prefix-p
                                                      (concat name "-") (car rule)))
                                                   (car extras)))))))
                  (unless existing (push (cons rule-name class) (car extras)))
                  (setcar sequence rule-name)))
              (setcar sequence (concat (car sequence) modifier))))
           ((memq character '(?^ ?$)) (error "Interior regexp anchor"))
           (t (setq literal (concat literal (char-to-string character))
                    index (1+ index))))))
      (let ((current (finish)))
        (if alternatives
            (concat "(" (mapconcat #'identity
                                   (append (nreverse alternatives) (list current))
                                   " | ") ")")
          current)))))

(defun nl-llm-regex-to-rule (pattern &optional name)
  "Return (ROOT-RHS . EXTRA-RULES) for supported anchored PATTERN."
  (unless (and (> (length pattern) 1) (= (aref pattern 0) ?^)
               (= (aref pattern (1- (length pattern))) ?$))
    (error "Unanchored pattern"))
  (let ((extras (list nil)))
    (let ((body (nl-llm-regex--fragment (substring pattern 1 -1) extras
                                        (or name "root"))))
      (cons (concat "\"\\\"\" "
                   (if (nl-llm-regex--top-alternative-p (substring pattern 1 -1))
                       body (concat "(" body ")"))
                   " \"\\\"\"")
            (nreverse (car extras))))))

(provide 'nl-llm-regex)
;;; nl-llm-regex.el ends here
