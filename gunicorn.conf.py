import multiprocessing  
  
bind = "0.0.0.0:8080"  
workers = 4  
timeout = 600  
worker_class = "sync"  
loglevel = "info"  
accesslog = "-"  
errorlog = "-"  
