#!/usr/bin/env python3
import cdsapi
import numpy as np
from datetime import date,timedelta
import os
import glob

sdate = date(1970,1,1)   # start date
edate = date(2024,4,1)   # end date

def dates_bwn_twodates(start_date, end_date):
    for n in range(int ((end_date - start_date).days)):
        #print(timedelta(n))
        yield start_date + timedelta(n)

datelist=list(dates_bwn_twodates(sdate,edate))

c = cdsapi.Client()

for dat in datelist:

  year=str(dat.year); month=str(dat.month).zfill(2); day=str(dat.day).zfill(2);
  REPORT_FOLDER = '/tank22/exports/ecmwf/era5/raw/PL/scripts/temp/{year_f}/'.format(year_f=year)
  #all_files = sorted(glob.glob(REPORT_FOLDER + 'an_sfc_ERA5_*'))
  #date_list = [os.path.basename(f).split('_')[-1].split('.')[0] for f in all_files]
  date_dl = year + "-" + month + "-" + day
  #if date_dl in date_list:
  #  print('skip')
  #else:
  print("=========================================================")
  print("Downloading {year}-{month}-{day}".format(year=year, month=month, day=day))
  c.retrieve('reanalysis-era5-complete', {
    'class': 'ea',
    'date': date_dl,
    'expver': '1',
    'levelist': '100/150/200/250/300/350/400/450/500/550/600/650/700/750/800/850/900',
    'levtype': 'pl',
    'param': '129.128/130.128/131/132/133.128/135.128/138.128/157.128',
    'stream': 'oper',
    'time': '00:00:00/06:00:00/12:00:00/18:00:00',
    'type': 'an',
    'area': '90.0/-180.0/-90.0/179.5',
    #'area': '49.0/4.0/44.0/12.0',
    'grid': '0.25/0.25',
    'format': 'netcdf', }, '/tank22/exports/ecmwf/era5/raw/PL/scripts/temp/{year_f}/an_pl025_ERA5_{year}-{month}-{day}'.format(year_f=year, year=year, month=month, day=day))
