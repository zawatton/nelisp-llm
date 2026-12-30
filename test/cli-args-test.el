;;; cli-args-test.el --- reference CLI argument parity checks  -*- lexical-binding: t; -*-
;; Run: make test-cli or make test-cli-nelisp.

(require 'cl-lib)
(load (expand-file-name "../lisp/nl-llm-args.el"
                        (file-name-directory (or load-file-name buffer-file-name
                                                 default-directory))) nil t)

(defvar nl-llm-cli-test--failures 0)

(defun nl-llm-cli-test--check (name value)
  (princ (format "%-36s %s\n" name (if value "PASS" "FAIL")))
  (unless value (setq nl-llm-cli-test--failures
                      (1+ nl-llm-cli-test--failures))))

(defun nl-llm-cli-test--read (path)
  (with-temp-buffer
    (let ((coding-system-for-read 'utf-8-unix)) (insert-file-contents path))
    (buffer-string)))

(defun nl-llm-cli-test--parse (arguments &optional program)
  "Parse ARGUMENTS and omit C++ default-only fields in smoke checks.
Random parameter oracles check those defaults against a compiled reference."
  (let ((parsed (nl-llm-args-parse arguments program)) result)
    (while parsed
      (let ((key (pop parsed)) (value (pop parsed)))
        (unless (or (eq key :default_template_kwargs)
                    (and (eq key :fit_params_min_ctx) (= value 4096))
                    (and (memq key '(:cpuparams_batch_strict_cpu
                                     :cpuparams_batch_priority
                                     :speculative_draft_cpuparams_strict_cpu
                                     :speculative_draft_cpuparams_priority
                                     :speculative_draft_cpuparams_batch_strict_cpu
                                     :speculative_draft_cpuparams_batch_priority))
                         (equal value 0))
                    (and (memq key '(:cpuparams_batch_poll
                                     :speculative_draft_cpuparams_poll
                                     :speculative_draft_cpuparams_batch_poll))
                         (equal value 50))
                    (and (memq key '(:cpuparams_batch_mask_valid
                                     :speculative_draft_cpuparams_mask_valid
                                     :speculative_draft_cpuparams_batch_mask_valid))
                         (null value)))
          (setq result (plist-put result key value)))))
    result))

(defun nl-llm-cli-test--advertised-names (help)
  (let (names)
    (dolist (line (split-string help "\n" t) (nreverse names))
      (let* ((overflow (and (>= (length line) 40)
                            (not (eq (aref line 39) ?\s))))
             (field (if overflow line (substring line 0 (min 40 (length line)))))
             (start 0))
        (while (string-match "\\(?:^\\|[ \t,]\\)\\(-\\{1,2\\}[A-Za-z0-9][A-Za-z0-9.-]*\\)" field start)
          (push (match-string 1 field) names)
          (setq start (match-end 0)))))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (fixture (expand-file-name "test/fixtures/llama-cli-help.txt" root))
       (help (nl-llm-cli-test--read fixture))
       (version (nl-llm-cli-test--read
                 (expand-file-name "test/fixtures/llama-cli-version.txt" root)))
       (completion (nl-llm-cli-test--read
                    (expand-file-name "test/fixtures/llama-cli-completion.bash" root)))
       (advertised (nl-llm-cli-test--advertised-names help))
       (parsed (nl-llm-args-option-names)))
  (nl-llm-cli-test--check "reference help bytes" (equal help (nl-llm-args-help)))
  (nl-llm-cli-test--check "all advertised option names"
                          (and (null (nl-llm-args-missing-options advertised parsed))
                               (null (nl-llm-args-missing-options parsed advertised))))
  (nl-llm-cli-test--check "reference defaults retained in metadata"
                          (and (equal (plist-get (gethash "--threads"
                                                           nl-llm-args--option-index)
                                                 :default-text)
                                      "-1")
                               (equal (plist-get (gethash "--ctx-size"
                                                           nl-llm-args--option-index)
                                                 :default-text)
                                      "0, 0 = loaded from model")))
  (nl-llm-cli-test--check "INI global, default, and named preset sections"
                          (let* ((path (expand-file-name
                                        "test/fixtures/cli-preset.ini" root))
                                 (global-default (nl-llm-args-read-ini path))
                                 (named (nl-llm-args-read-ini path "small")))
                            (and (= (plist-get global-default :cpuparams_n_threads) 2)
                                 (= (plist-get global-default :n_ctx) 64)
                                 (= (plist-get named :cpuparams_n_threads) 2)
                                 (= (plist-get named :n_ctx) 128)
                                 (plist-member named :no_perf)
                                 (eq (plist-get named :no_perf) t))))
  (nl-llm-cli-test--check "system config then environment then CLI precedence"
                          (let ((process-environment
                                 (copy-sequence process-environment)))
                            (setenv "LLAMA_ARG_THREADS" nil)
                            (setenv "LLAMA_ARG_CTX_SIZE" "72")
                            (setenv "XDG_CONFIG_HOME"
                                    (expand-file-name
                                     "test/fixtures/config-home" root))
                            (let ((env-result (nl-llm-cli-test--parse nil))
                                  (cli-result (nl-llm-cli-test--parse
                                               '("--threads" "8"))))
                              (and (= (plist-get env-result :cpuparams_n_threads) 4)
                                   (= (plist-get env-result :n_ctx) 72)
                                   (= (plist-get cli-result :cpuparams_n_threads) 8)
                                   (= (plist-get cli-result :n_ctx) 72)))))
  (nl-llm-cli-test--check "Windows config precedence and legacy migration"
                          (let* ((base (make-temp-file "nl-llm-win-config-" t))
                                 (program-data (expand-file-name "program" base))
                                 (app-data (expand-file-name "user" base))
                                 (legacy (expand-file-name "llama.cpp/config.ini"
                                                           app-data))
                                 (current (expand-file-name "llama/config.ini"
                                                            app-data))
                                 (process-environment
                                  (copy-sequence process-environment))
                                 values)
                            (unwind-protect
                                (progn
                                  (make-directory (file-name-directory legacy) t)
                                  (make-directory
                                   (expand-file-name "llama.cpp" program-data) t)
                                  (make-directory
                                   (expand-file-name "llama" program-data) t)
                                  (with-temp-file
                                      (expand-file-name "llama.cpp/config.ini"
                                                        program-data)
                                    (insert "[*]\nthreads = 2\n"))
                                  (with-temp-file
                                      (expand-file-name "llama/config.ini"
                                                        program-data)
                                    (insert "[*]\nthreads = 3\n"))
                                  (with-temp-file legacy
                                    (insert "[*]\nthreads = 7\n"))
                                  (setenv "PROGRAMDATA" program-data)
                                  (setenv "APPDATA" app-data)
                                  (setenv "XDG_CONFIG_HOME" nil)
                                  (setq values
                                        (nl-llm-args--system-ini-defaults
                                         'windows-nt))
                                  (and (= (plist-get values
                                                     :cpuparams_n_threads) 7)
                                       (file-exists-p current)
                                       (not (file-exists-p legacy))))
                              (delete-directory base t))))
  (nl-llm-cli-test--check "program option inventories"
                          (let ((ok (= (length nl-llm-args-program-option-names) 8)))
                            (dolist (entry nl-llm-args-program-option-names)
                              (let ((file (expand-file-name
                                           (concat (car entry) "-help.txt")
                                           (expand-file-name "test/fixtures" root))))
                                (let ((actual (and (file-readable-p file)
                                                   (nl-llm-cli-test--advertised-names
                                                    (nl-llm-cli-test--read file)))))
                                  (unless (and actual
                                               (null (nl-llm-args-missing-options
                                                      (cdr entry) actual))
                                               (null (nl-llm-args-missing-options
                                                      actual (cdr entry))))
                                    (setq ok nil)))))
                            ok))
  (nl-llm-cli-test--check "missing-option negative control"
                          (let* ((without (cdr parsed))
                                 (missing (nl-llm-args-missing-options parsed without)))
                            (and (= (length missing) 1)
                                 (equal (car missing) (car parsed)))))
  (nl-llm-cli-test--check "-h, --help, --usage aliases"
                          (and (equal (nl-llm-cli-test--parse '("-h")) '(:usage t))
                               (equal (nl-llm-cli-test--parse '("--help")) '(:usage t))
                               (equal (nl-llm-cli-test--parse '("--usage")) '(:usage t))))
  (nl-llm-cli-test--check "version output and parse"
                          (and (equal version (nl-llm-args-version))
                               (equal (nl-llm-cli-test--parse '("--version"))
                                      '(:version t))))
  (nl-llm-cli-test--check "bash completion output and parse"
                          (and (equal completion (nl-llm-args-bash-completion))
                               (equal (nl-llm-cli-test--parse '("--completion-bash"))
                                      '(:completion t))))
  (nl-llm-cli-test--check "positional arguments rejected like reference"
                          (and (condition-case nil
                                   (progn (nl-llm-cli-test--parse '("prompt text")) nil)
                                 (user-error t))
                               (condition-case nil
                                   (progn (nl-llm-cli-test--parse '("--" "prompt")) nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "unknown option diagnostic matches reference"
                          (equal (condition-case error-data
                                     (progn (nl-llm-cli-test--parse '("--not-a-real-option")) nil)
                                   (user-error (error-message-string error-data)))
                                 "error: invalid argument: --not-a-real-option"))
  (nl-llm-cli-test--check "missing option value diagnostic matches reference"
                          (equal (condition-case error-data
                                     (progn (nl-llm-cli-test--parse '("--threads")) nil)
                                   (user-error (error-message-string error-data)))
                                 "error while handling argument \"--threads\": expected value for argument"))
  (nl-llm-cli-test--check "prompt-cache-all interactive final check matches reference"
                          (equal (condition-case error-data
                                     (progn (nl-llm-cli-test--parse
                                             '("--prompt-cache-all" "--interactive")
                                             "llama-completion") nil)
                                   (user-error (error-message-string error-data)))
                                 "error: --prompt-cache-all not supported in interactive mode yet\n"))
  (nl-llm-cli-test--check "ignore-eos grammar final check matches reference"
                          (equal (condition-case error-data
                                     (progn (nl-llm-cli-test--parse
                                             '("--ignore-eos" "--grammar" "root ::= x")) nil)
                                   (user-error (error-message-string error-data)))
                                 "error: --ignore-eos is not supported with --grammar or --json-schema\n"))
  (nl-llm-cli-test--check "help skips empty model requirement"
                          (let ((parsed (nl-llm-args-parse
                                         '("--model" "" "--help"))))
                            (and (plist-get parsed :usage)
                                 (equal (plist-get parsed :model_path) ""))))
  (nl-llm-cli-test--check "speculative type reports first invalid list item"
                          (condition-case err
                              (progn (nl-llm-args-parse
                                      '("--spec-type" "1,2,3" "--help"))
                                     nil)
                            (user-error
                             (equal (error-message-string err)
                                    "error while handling argument \"--spec-type\": unknown speculative type: 1"))))
  (nl-llm-cli-test--check "invalid model URL final diagnostic matches reference"
                          (equal (condition-case error-data
                                     (progn (nl-llm-cli-test--parse
                                             '("--model-url" "not-a-url")) nil)
                                   (user-error (error-message-string error-data)))
                                 "invalid URL: no scheme"))
  (nl-llm-cli-test--check "invalid HF repo final diagnostic matches reference"
                          (equal (condition-case error-data
                                     (progn (nl-llm-cli-test--parse
                                             '("--hf-repo" "invalid")) nil)
                                   (user-error (error-message-string error-data)))
                                 "error: invalid HF repo format, expected <user>/<model>[:quant]\n"))
  (nl-llm-cli-test--check "chat template final validation matches reference"
                          (and (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--chat-template" "gemma")
                                        "llama-completion")
                                       :chat_template)
                                      "gemma")
                               (equal (condition-case error-data
                                          (progn
                                            (nl-llm-cli-test--parse
                                             '("--chat-template" "0x")
                                             "llama-completion") nil)
                                        (user-error (error-message-string error-data)))
                                      (concat
                                       "error: the supplied chat template is not supported: 0x\n"
                                       "\nnote: llama.cpp was started without --jinja, "
                                       "we only support commonly used templates"))
                               (plist-get (nl-llm-cli-test--parse
                                           '("--chat-template" "0x" "--jinja")
                                           "llama-completion")
                                          :use_jinja)))
  (nl-llm-cli-test--check "llama-cli help returns before template final validation"
                          (and (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--chat-template" "0x" "--help")
                                        "llama-cli")
                                       :chat_template)
                                      "0x")
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--chat-template" "0x") "llama-cli")
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "integer value options"
                          (let ((threads (nl-llm-cli-test--parse '("--threads" "4")))
                                (context (nl-llm-cli-test--parse '("--ctx-size" "0"))))
                            (and (= (plist-get threads :cpuparams_n_threads) 4)
                                 (plist-get threads :moe_cache_fit_keep_threads)
                                 (= (plist-get context :n_ctx) 0)
                                 (= (plist-get context :fit_params_min_ctx) -1))))
  (nl-llm-cli-test--check "numeric conversions follow common arg handlers"
                          (let ((values (nl-llm-cli-test--parse
                                         '("--threads" "  +2tail"
                                           "--temp" "0.5suffix"))))
                            (and (= (plist-get values :cpuparams_n_threads) 2)
                                 (= (plist-get values :sampling_temp) 0.5)
                                 (condition-case nil
                                     (progn
                                       (nl-llm-cli-test--parse
                                        '("--threads" "2147483648"))
                                       nil)
                                   (user-error t)))))
  (nl-llm-cli-test--check "string range value option"
                          (let ((parsed (nl-llm-cli-test--parse '("--cpu-range" "1-4"))))
                            (and (equal (plist-get parsed :cpuparams_cpumask) "1-4")
                                 (plist-get parsed :cpuparams_mask_valid))))
  (nl-llm-cli-test--check "long option underscores normalize and equals reject"
                          (and (let ((parsed (nl-llm-cli-test--parse
                                              '("--threads_batch" "3"))))
                                 (and (= (plist-get parsed :cpuparams_batch_n_threads) 3)
                                      (plist-get parsed :moe_cache_fit_keep_threads_batch)))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse '("--threads=3"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "CPU range format follows reference"
                          (and (equal (plist-get
                                       (nl-llm-cli-test--parse '("--cpu-range" "-1-4"))
                                       :cpuparams_cpumask)
                                      "-1-4")
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse '("--cpu-range" "abc"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "CPU range follows reference stoull rules"
                          (equal
                           (mapcar #'nl-llm-args--cpu-range-valid-p
                                   '("-" "-1" "0-0" "511-511" "4-2"
                                     "1x-2tail" " 1- 2" "+1-+2" "1-2,3"
                                     "" "512-512" "x1-2" "3--4"
                                     "1-999999999999999999999999"))
                           '(t t t t t t t t t nil nil nil nil nil)))
  (nl-llm-cli-test--check "CPU range error reports stoull when an endpoint has no digits"
                          (equal (condition-case err
                                     (progn (nl-llm-cli-test--parse
                                             '("--cpu-range" "x-x")) nil)
                                   (user-error (error-message-string err)))
                                 "error while handling argument \"--cpu-range\": stoull"))
  (nl-llm-cli-test--check "CPU range bounds report the reference range error"
                          (equal (condition-case err
                                     (progn (nl-llm-cli-test--parse
                                             '("--cpu-range" "512-512")) nil)
                                   (user-error (error-message-string err)))
                                 "error while handling argument \"--cpu-range\": invalid range"))
  (nl-llm-cli-test--check "CPU mask follows reference hex rules"
                          (and (nl-llm-args--cpu-mask-valid-p "")
                               (nl-llm-args--cpu-mask-valid-p "0x")
                               (nl-llm-args--cpu-mask-valid-p "aF09")
                               (nl-llm-args--cpu-mask-valid-p
                                (concat (make-string 128 ?f) "x"))
                               (not (nl-llm-args--cpu-mask-valid-p "0Xff"))
                               (not (nl-llm-args--cpu-mask-valid-p "0xg"))
                               (not (nl-llm-args--cpu-mask-valid-p
                                     (concat (make-string 127 ?f) "z")))))
  (nl-llm-cli-test--check "CPU mask validator reaches option families"
                          (and
                           (let ((parsed (nl-llm-cli-test--parse '("--cpu-mask" "0x"))))
                             (and (equal (plist-get parsed :cpuparams_cpumask) "0x")
                                  (plist-get parsed :cpuparams_mask_valid)))
                           (let ((parsed (nl-llm-cli-test--parse
                                          '("--threads-batch" "2" "--cpu-mask-batch" "deadbeef"))))
                             (and (equal (plist-get parsed :cpuparams_batch_cpumask) "deadbeef")
                                  (plist-get parsed :cpuparams_batch_mask_valid)))
                           (condition-case nil
                               (progn
                                 (nl-llm-cli-test--parse
                                  '("--spec-draft-cpu-mask" "0xg"))
                                 nil)
                             (user-error t))))
  (nl-llm-cli-test--check "CPU validators apply to preset values"
                          (let ((preset (nl-llm-args-parse-ini
                                         "[default]\ncpu-range=1x-2z\ncpu-mask=0xAf\n")))
                            (and (equal (plist-get preset :cpuparams_cpumask) "0xAf")
                                 (condition-case nil
                                     (progn
                                       (nl-llm-args-parse-ini
                                        "[default]\ncpu-mask=bag\n")
                                       nil)
                                   (user-error t)))))
  (nl-llm-cli-test--check "float values and reference range check"
                          (let ((values (nl-llm-cli-test--parse
                                         '("--moe-cache-cpu-share" "0.5"
                                           "--spec-draft-p-split" "2.0"))))
                            (and (= (plist-get values :moe_cache_cpu_share) 0.5)
                                 (= (plist-get values :speculative_draft_p_split) 2.0)
                                 (condition-case nil
                                     (progn
                                       (nl-llm-cli-test--parse
                                        '("--moe-cache-cpu-share" "1.1"))
                                       nil)
                                   (user-error t)))))
  (nl-llm-cli-test--check "logit bias compound value keeps captured fields"
                          (and (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--logit-bias" "1-4"))
                                       :sampling_logit_bias)
                                      '([1 -4.0]))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--logit-bias" "bad"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "two-value option maps both reference fields"
                          (and (equal
                                (nl-llm-cli-test--parse
                                 '("--control-vector-layer-range" "2" "7"))
                                '(:control_vector_layer_start 2
                                  :control_vector_layer_end 7))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--control-vector-layer-range" "2"))
                                     nil)
                                 (user-error t))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--control-vector-layer-range" "x" "7"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "numeric boolean hints follow handler field types"
                          (let ((poll (nl-llm-cli-test--parse '("--poll" "101")))
                                (strict (nl-llm-cli-test--parse
                                         '("--cpu-strict" "2tail"))))
                            (and (= (plist-get poll :cpuparams_poll) 101)
                                 (= (plist-get poll :cpuparams_batch_poll) 101)
                                 (eq (plist-get strict :cpuparams_strict_cpu) t)
                                 (eq (plist-get strict :cpuparams_batch_strict_cpu) t))))
  (nl-llm-cli-test--check "priority source range and numeric prefixes"
                          (and (equal (plist-get
                                      (gethash "--prio" nl-llm-args--option-index)
                                      :value-range)
                                     '(-1 . 3))
                               (= (plist-get
                                   (nl-llm-cli-test--parse '("--prio" "-1tail"))
                                   :cpuparams_priority)
                                  -1)
                               (= (plist-get
                                   (nl-llm-cli-test--parse '("--prio" "3"))
                                   :cpuparams_priority)
                                  3)
                               (condition-case nil
                                   (progn (nl-llm-cli-test--parse '("--prio" "-2")) nil)
                                 (user-error t))
                               (condition-case nil
                                   (progn (nl-llm-cli-test--parse '("--prio" "4tail")) nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "batch priority validates and retains its own value"
                          (and (= (plist-get
                                   (nl-llm-cli-test--parse
                                    '("--threads-batch" "2" "--prio-batch" "3"))
                                   :cpuparams_batch_priority)
                                  3)
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--threads-batch" "2" "--prio-batch" "-1"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "draft priority and ngram minimum checks"
                          (and (= (plist-get
                                   (nl-llm-args-parse '("--spec-draft-prio" "0"))
                                   :speculative_draft_cpuparams_priority)
                                  0)
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse '("--repeat-last-n" "-1"))
                                     nil)
                                 (user-error t))
                               (= (plist-get
                                   (nl-llm-cli-test--parse
                                    '("--spec-ngram-simple-min-hits" "1"))
                                   :speculative_ngram_simple_min_hits)
                                  1)
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--spec-ngram-simple-min-hits" "0"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "temperature clamps at zero like reference"
                          (= (plist-get
                              (nl-llm-cli-test--parse '("--temp" "-2.5"))
                              :sampling_temp)
                             0.0))
  (nl-llm-cli-test--check "float values round like std::stof"
                          (and (= (plist-get
                                   (nl-llm-cli-test--parse
                                    '("--rope-freq-base" "0.123456789"))
                                   :rope_freq_base)
                                  0.12345679104328156)
                               (= (plist-get
                                   (nl-llm-cli-test--parse '("--temp" "0x1p2tail"))
                                   :sampling_temp)
                                  4.0)
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--rope-freq-base" "1e-46"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "generated enum value checks"
                          (and (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--flash-attn" "auto"))
                                       :flash_attn_type)
                                      -1)
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--split-mode" "row"))
                                       :split_mode)
                                      2)
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--flash-attn" "enabled"))
                                       :flash_attn_type)
                                      1)
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--flash-attn" "-1"))
                                       :flash_attn_type)
                                      -1)
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--color" "enabled"))
                                       :use_color)
                                      t)
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--reasoning" "disabled"))
                                       :enable_reasoning)
                                      0)
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--spec-draft-sampling"
                                          "probabilistic"))
                                       :speculative_draft_probabilistic)
                                      "probabilistic")
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--flash-attn" "yes"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "enum values checked in environment and preset"
                          (and
                           (let ((process-environment
                                  (copy-sequence process-environment)))
                             (setenv "LLAMA_ARG_FLASH_ATTN" "auto")
                             (= (plist-get (nl-llm-cli-test--parse nil)
                                           :flash_attn_type)
                                -1))
                           (condition-case nil
                               (let ((process-environment
                                      (copy-sequence process-environment)))
                                 (setenv "LLAMA_ARG_FLASH_ATTN" "yes")
                                 (nl-llm-cli-test--parse nil)
                                 nil)
                             (user-error t))
                           (= (plist-get (nl-llm-args-parse-ini
                                          "[default]\nflash-attn=off\n")
                                         :flash_attn_type)
                              0)
                           (condition-case nil
                               (progn
                                 (nl-llm-args-parse-ini
                                  "[default]\nflash-attn=yes\n")
                                 nil)
                             (user-error t))))
  (nl-llm-cli-test--check "handler enum and file checks"
                          (and (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--cache-type-k" "q5_1"))
                                       :cache_type_k)
                                      "q5_1")
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--cache-type-k" "q5_2"))
                                     nil)
                                 (user-error t))
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--numa" "numactl")) :numa)
                                      3)
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse '("--numa" "enabled"))
                                     nil)
                                 (user-error t))
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--system-prompt-file"
                                          "test/fixtures/llama-cli-help.txt"))
                                       :system_prompt)
                                      (substring
                                       (nl-llm-cli-test--read
                                        "test/fixtures/llama-cli-help.txt")
                                       0 -1))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--system-prompt-file"
                                        "not-a-real-prompt-file"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "generated backend-dependent and compound handler checks"
                          (and (equal (plist-get
                                       (nl-llm-cli-test--parse '("--device" "none"))
                                       :devices)
                                      '(nil))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse '("--device" "CPU"))
                                     nil)
                                 (user-error t))
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--override-tensor" "blk.0=CPU"))
                                       :tensor_buft_overrides)
                                      (list ["blk.0" "CPU"]))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--override-tensor" "blk.0=BAD"))
                                     nil)
                                 (user-error t))
                               (equal (plist-get
                                       (nl-llm-cli-test--parse
                                        '("--override-kv"
                                          "key=bool:false,name=str:alpha"))
                                       :kv_overrides)
                                      (list ["key" "bool" nil]
                                            ["name" "str" "alpha"]))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse
                                      '("--override-kv" "key=bool:maybe"))
                                     nil)
                                 (user-error t))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse '("--rpc" "host:50052"))
                                     nil)
                                 (user-error t))
                               (equal (plist-get
                                       (nl-llm-cli-test--parse '("--fit-target" "0,1"))
                                      :fit_params_target)
                                      (append (list 0 1048576)
                                              (make-list 14 1073741824)))
                               (condition-case nil
                                   (progn
                                     (nl-llm-cli-test--parse '("--fit-target" "off"))
                                     nil)
                                 (user-error t))))
  (nl-llm-cli-test--check "template kwargs follow JSON dump and callback maps"
                          (let* ((parsed (nl-llm-args-parse
                                          '("-m" "probe.gguf"
                                            "--chat-template-kwargs" "{\"x\":1,\"s\":\"v\"}"
                                            "--reasoning" "off"
                                            "--reasoning-effort" "high"
                                            "--no-reasoning-preserve") "llama-cli"))
                                 (kwargs (plist-get parsed :default_template_kwargs)))
                            (and (equal (cdr (assoc "x" kwargs)) "1")
                                 (equal (cdr (assoc "s" kwargs)) "\"v\"")
                                 (equal (cdr (assoc "enable_thinking" kwargs)) "false")
                                 (equal (cdr (assoc "reasoning_effort" kwargs)) "\"high\"")
                                 (equal (cdr (assoc "preserve_reasoning" kwargs)) "false"))))
  (nl-llm-cli-test--check "default reasoning effort erases template override"
                          (let* ((parsed (nl-llm-args-parse
                                          '("-m" "probe.gguf"
                                            "--reasoning-effort" "high"
                                            "--reasoning-effort" "default") "llama-cli"))
                                 (kwargs (plist-get parsed :default_template_kwargs)))
                            (and (= (length kwargs) 1)
                                 (equal (car kwargs)
                                        '("preserve_reasoning" . "true")))))
  (nl-llm-cli-test--check "boolean negation"
                          (and (let ((parsed (nl-llm-cli-test--parse '("--perf"))))
                                 (and (null (plist-get parsed :no_perf))
                                      (null (plist-get parsed :sampling_no_perf))))
                               (let ((parsed (nl-llm-cli-test--parse '("--no-perf"))))
                                 (and (plist-get parsed :no_perf)
                                      (plist-get parsed :sampling_no_perf)))))
  (nl-llm-cli-test--check "inverted KV offload boolean"
                          (and (equal (nl-llm-cli-test--parse '("--kv-offload"))
                                      '(:no_kv_offload nil))
                               (equal (nl-llm-cli-test--parse '("--no-kv-offload"))
                                      '(:no_kv_offload t))))
  (nl-llm-cli-test--check "standalone no-host flag maps directly"
                          (equal (nl-llm-cli-test--parse '("--no-host"))
                                 '(:no_host t)))
  (nl-llm-cli-test--check "LLAMA_ARG_THREADS environment precedence"
                          (let ((process-environment
                                 (copy-sequence process-environment)))
                            (setenv "LLAMA_ARG_THREADS" "7")
                            (let ((env-result (nl-llm-cli-test--parse nil))
                                  (cli-result (nl-llm-cli-test--parse '("--threads" "4"))))
                              (and (= (plist-get env-result :cpuparams_n_threads) 7)
                                   (plist-get env-result :moe_cache_fit_keep_threads)
                                   (= (plist-get cli-result :cpuparams_n_threads) 4)
                                   (plist-get cli-result :moe_cache_fit_keep_threads)))))
  (nl-llm-cli-test--check "invalid thread environment rejected first"
                          (let ((process-environment
                                 (copy-sequence process-environment)))
                            (setenv "LLAMA_ARG_THREADS" "bad")
                            (condition-case nil
                                (progn (nl-llm-cli-test--parse '("--threads" "4")) nil)
                              (user-error t))))
  (nl-llm-cli-test--check "environment defaults and CLI precedence"
                          (let ((process-environment
                                 (copy-sequence process-environment)))
                            (setenv "LLAMA_ARG_THREADS" nil)
                            (setenv "LLAMA_ARG_CTX_SIZE" "64")
                            (setenv "LLAMA_ARG_PERF" "0")
                            (let ((defaults (nl-llm-cli-test--parse nil)))
                              (setenv "LLAMA_ARG_PERF" "enabled")
                              (let ((enabled (nl-llm-cli-test--parse nil)))
                                (setenv "LLAMA_ARG_PERF" "disabled")
                                (let ((disabled (nl-llm-cli-test--parse nil))
                                      (overridden (nl-llm-cli-test--parse
                                                   '("--ctx-size" "9"))))
                                  (and (= (plist-get defaults :n_ctx) 64)
                                       (plist-member defaults :no_perf)
                                       (eq (plist-get defaults :no_perf) t)
                                       (null (plist-get enabled :no_perf))
                                       (eq (plist-get disabled :no_perf) t)
                                       (= (plist-get overridden :n_ctx) 9)))))))
  (nl-llm-cli-test--check "invalid boolean environment is rejected"
                          (let ((process-environment
                                 (copy-sequence process-environment)))
                            (setenv "LLAMA_ARG_THREADS" nil)
                            (setenv "LLAMA_ARG_PERF" "bad")
                            (condition-case nil
                                (progn (nl-llm-cli-test--parse nil) nil)
                              (user-error t))))
  (nl-llm-cli-test--check "missing and invalid values rejected"
                          (and (condition-case nil
                                   (progn (nl-llm-cli-test--parse '("--threads")) nil)
                                 (user-error t))
                               (condition-case nil
                                   (progn (nl-llm-cli-test--parse '("--threads" "nope")) nil)
                                 (user-error t)))))

(nl-llm-cli-test--check
 "nested common parameter paths are flattened from reference handlers"
 (let ((parsed (nl-llm-cli-test--parse
                '("--dry-multiplier" "1.25"
                  "--dry-sequence-breaker" "END"
                  "--file" "test/fixtures/llama-cli-help.txt"
                  "--model" "m.gguf" "--mmproj" "x.gguf"
                  "--cpu-mask" "0x7" "--repeat-last-n" "17"))))
   (and (= (plist-get parsed :sampling_dry_multiplier) 1.25)
        (equal (plist-get parsed :sampling_dry_sequence_breakers) '("END"))
        (equal (plist-get parsed :prompt_file)
               "test/fixtures/llama-cli-help.txt")
        (equal (plist-get parsed :model_path) "m.gguf")
        (equal (plist-get parsed :mmproj_path) "x.gguf")
        (equal (plist-get parsed :cpuparams_cpumask) "0x7")
        (plist-get parsed :cpuparams_mask_valid)
        (= (plist-get parsed :sampling_n_prev) 64)
        (= (plist-get parsed :sampling_penalty_last_n) 17))))

(let ((reference-count
       (with-temp-buffer
         (insert-file-contents
          (expand-file-name "fixtures/thread-hardware-concurrency.txt"
                            (file-name-directory (or load-file-name buffer-file-name))))
         (string-to-number (string-trim (buffer-string))))))
  (nl-llm-cli-test--check
   "thread postprocessing matches hardware_concurrency"
   (and (= (nl-llm-args--hardware-concurrency) reference-count)
        (let ((parsed (nl-llm-cli-test--parse
                       '("--threads" "0" "--threads-batch" "-2"
                         "--spec-draft-threads" "-1"
                         "--spec-draft-threads-batch" "3"))))
          (and (= (plist-get parsed :cpuparams_n_threads) reference-count)
               (= (plist-get parsed :cpuparams_batch_n_threads) reference-count)
               (= (plist-get parsed :speculative_draft_cpuparams_n_threads) reference-count)
               (= (plist-get parsed :speculative_draft_cpuparams_batch_n_threads) 3)
               (plist-get parsed :moe_cache_fit_keep_threads)
               (plist-get parsed :moe_cache_fit_keep_threads_batch)))
        (let ((process-environment (copy-sequence process-environment)))
          (setenv "LLAMA_ARG_THREADS" "0")
          (let ((parsed (nl-llm-cli-test--parse nil)))
            (and (= (plist-get parsed :cpuparams_n_threads) reference-count)
                 (plist-get parsed :moe_cache_fit_keep_threads)))))))
(nl-llm-cli-test--check
 "repeated reverse prompts append like antiprompt vector"
 (equal (nl-llm-cli-test--parse
         '("--reverse-prompt" "first" "--reverse-prompt" "second"))
        '(:antiprompt ("first" "second"))))
(nl-llm-cli-test--check
 "repeated logit biases append parsed token-float pairs"
 (equal (nl-llm-cli-test--parse
         '("--logit-bias" "1-4" "--logit-bias" "2+3"))
        '(:sampling_logit_bias ([1 -4.0] [2 3.0]))))
(nl-llm-cli-test--check
 "scaled adapter handlers return source-ordered fields"
 (equal (nl-llm-cli-test--parse
         '("--lora-scaled" "a:1.5,b:2e0tail"
           "--control-vector-scaled" "c:-.25"))
        '(:lora_adapters (["a" 1.5] ["b" 2.0])
          :control_vectors ([-0.25 "c"]))))
(nl-llm-cli-test--check
 "device list parser preserves reference none sentinels"
 (equal (nl-llm-cli-test--parse
         '("--device" "none" "--spec-draft-device" "none"
           "--mmproj-device" "none"))
        '(:devices (nil) :speculative_draft_devices (nil)
          :mmproj_use_gpu nil)))
(nl-llm-cli-test--check
 "multimodal projector rejects multiple resolved devices"
 (condition-case nil
     (progn
       (nl-llm-args--validate-value
        '(:validator "device-list" :allowed-values ("GPU")
          :value-transform "mmproj-device") "GPU,GPU" "--mmproj-device")
       nil)
   (error t)))
(nl-llm-cli-test--check
 "device handler keeps names in order before null sentinel"
 (equal (nl-llm-args--handler-values "GPU,ACCEL" "--device" "device-list")
        '("GPU" "ACCEL" nil)))
(nl-llm-cli-test--check
 "multimodal projector enables GPU for one resolved device"
 (equal (nl-llm-args--validate-value
         '(:validator "device-list" :allowed-values ("GPU")
           :value-transform "mmproj-device") "GPU" "--mmproj-device")
        t))
  (nl-llm-cli-test--check "void environment values follow truthy-only source dispatch"
                          (let ((process-environment
                                 (copy-sequence process-environment)))
                            (setenv "LLAMA_ARG_SWA_FULL" "auto")
                            (let ((result (nl-llm-cli-test--parse '("--help") "llama-cli")))
                              (not (plist-member result :swa_full)))))
  (nl-llm-cli-test--check "boolean environment values use parse_bool_value"
                          (let ((process-environment
                                 (copy-sequence process-environment)))
                            (setenv "LLAMA_ARG_PERF" "bad")
                            (equal (condition-case error-data
                                       (progn
                                         (nl-llm-cli-test--parse '("--help") "llama-cli")
                                         nil)
                                     (user-error (error-message-string error-data)))
                                    "invalid boolean value")))
(nl-llm-cli-test--check
 "tensor buffer overrides append decoded pattern pairs"
 (equal (nl-llm-cli-test--parse
         '("--override-tensor" "attn=CPU,ffn=CPU"
           "--override-tensor" "output=CPU"))
        '(:tensor_buft_overrides (["attn" "CPU"] ["ffn" "CPU"]
                                  ["output" "CPU"]))))
(nl-llm-cli-test--check
 "unscaled adapter handlers supply reference default scales"
 (equal (nl-llm-cli-test--parse
         '("--lora" "a,b" "--control-vector" "x,y"))
        '(:lora_adapters (["a" 1.0] ["b" 1.0])
          :control_vectors ([1.0 "x"] [1.0 "y"]))))
(nl-llm-cli-test--check
 "repeated scaled adapters append after CSV fields"
 (equal (nl-llm-cli-test--parse
         '("--lora-scaled" "a:1,b:2" "--lora-scaled" "c:3"
           "--control-vector-scaled" "x:4" "--control-vector-scaled" "y:5,z:6"))
        '(:lora_adapters (["a" 1.0] ["b" 2.0] ["c" 3.0])
          :control_vectors ([4.0 "x"] [5.0 "y"] [6.0 "z"]))))
(nl-llm-cli-test--check
 "KV overrides parse typed values and append in order"
 (equal (nl-llm-cli-test--parse
         '("--override-kv" "a=int:-2tail,b=float:1.5x"
           "--override-kv" "c=bool:true,d=str:text"))
        '(:kv_overrides (["a" "int" -2] ["b" "float" 1.5]
                         ["c" "bool" t] ["d" "str" "text"]))))
(nl-llm-cli-test--check
 "KV override error names the first reference CSV item"
 (equal (condition-case err
            (progn (nl-llm-cli-test--parse
                    '("--override-kv" "first=int:1,second=bool:maybe")) nil)
          (user-error (error-message-string err)))
        "error while handling argument \"--override-kv\": error: Invalid type for KV override: second=bool:maybe"))
(nl-llm-cli-test--check
 "invalid integer wraps the common handler exception"
 (equal (condition-case err
            (progn (nl-llm-cli-test--parse '("--threads" "bad")) nil)
          (user-error (error-message-string err)))
        "error while handling argument \"--threads\": stoi"))
(nl-llm-cli-test--check
 "invalid enum keeps the common handler exception"
 (equal (condition-case err
            (progn (nl-llm-cli-test--parse '("--split-mode" "bad")) nil)
          (user-error (error-message-string err)))
        "error while handling argument \"--split-mode\": invalid value"))
(nl-llm-cli-test--check
 "invalid CPU mask keeps the common handler exception"
 (equal (condition-case err
            (progn (nl-llm-cli-test--parse '("--cpu-mask" "0xg")) nil)
          (user-error (error-message-string err)))
        "error while handling argument \"--cpu-mask\": invalid cpumask"))
(nl-llm-cli-test--check
 "server API-key CSV handler drops empty entries"
 (equal (nl-llm-cli-test--parse
         '("--api-key" ",alpha,,beta," "--api-key" "") "llama-server")
        '(:api_keys ("alpha" "beta"))))
(nl-llm-cli-test--check
 "server repeated empty API-key value preserves earlier keys"
 (equal (nl-llm-cli-test--parse
         '("--api-key" "alpha" "--api-key" "") "llama-server")
        '(:api_keys ("alpha"))))
(nl-llm-cli-test--check
 "batched-bench integer lists use source fields and vector order"
 (equal (nl-llm-cli-test--parse
         '("-npp" "1,2tail" "-npp" "3," "-ntg" "4,5" "-npl" "2"
           "--output-format" "jsonl") "llama-batched-bench")
        '(:n_pp (1 2 3) :n_tg (4 5) :n_pl (2)
          :batched_bench_output_jsonl t)))
(when (> nl-llm-cli-test--failures 0)
  (kill-emacs 1))
(princ (format "checks=57 failures=%d\n" nl-llm-cli-test--failures))
