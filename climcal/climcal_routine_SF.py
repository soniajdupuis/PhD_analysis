import xarray as xr
import os


# access from home folder
# tp and z computed with v5 version

var_SF = [ 't2m', 'd2m']

output_folder = '/scratch2/sdupuis/extract_var'

# already select the ROI in the file reading?
max_lat_ROI = 75
min_lat_ROI = 50
min_lon_ROI = 100
max_lon_ROI = 150

for year in range(1960,2022):
    var = xr.open_mfdataset(f'/mnt/climstor/ecmwf/era5/raw/SFC/data/{year}/*.nc', chunks={'lat':200, 'lon':200}, parallel=True)
    print(var)
    for variable in var_SF:
        print(variable)
        var_extract = var[variable].sel(lat=slice(min_lat_ROI, max_lat_ROI), lon=slice(min_lon_ROI, max_lon_ROI))
        #var_extract = var[variable]
        var_extract = var_extract.where((var_extract.time.dt.hour%6 == 0), drop=True)
        print(var_extract)
        # save separately ? try to save in one block ?

        path = os.path.join(output_folder, variable+'_SFC')
        if not os.path.exists(path):
            try:
                os.makedirs(path)
            except OSError as error:
                print(error)

        # save separately and compress ? try like this
        enc = {'dtype': 'int16',
                   'scale_factor': 0.01,
                   'zlib': True,
                   'complevel': 6,
                   'shuffle':True,
                   '_FillValue': -32767,
                   'add_offset': 0.0}
        enco = {str(variable): enc}

        enc = {'zlib': True,
                   'complevel': 6,
                   'shuffle':True,
                   '_FillValue': -32767,
                   }
        enco = {str(variable): enc }
# try with no compression, v3 is slightly compressed only, otherwise way too big
        var_extract.to_netcdf(os.path.join(path, f'Lena_an_SFC_ERA5_{year}_{variable}_v4.nc'), encoding=enco)
