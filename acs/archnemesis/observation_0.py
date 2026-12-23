import archnemesis as ans
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as matplotlib
from copy import *

#!/usr/local/bin/python3
# -*- coding: utf-8 -*-

###############################################################################################

"""
Created on Tue Mar 29 17:27:12 2021

@author: juanalday

Python class with several functions that are useful for reading and analysing the retrievals from the ACS observations

"""

class observation_0:

    def __init__(self, NAME='', POSITION=3, Latitude=0.0, Longitude=0.0, Ls=0.0, Loct=0.0, NP=2, NGAS=1, NWIN=1, NISOR=1):

        """
        Inputs
        ------
        @param NAME: str,
            Name of the ACS MIR observation
        @param POSITION: int,
            Secondary grating position used in the observation
        @param Latitude: float,
            Latitude of the observation (deg)
        @param Longitude: float,
            Longitude of the observation (deg)
        @param Ls: float
            Solar longitude (deg)
        @param Loct: float,
            Local time (h)
        @param NGAS: int,
            Number of retrieved gases in the atmosphere
        @param NP: int,
            Number of altitude points in profile
        @param NWIN: int,
            Number of windows over which the parameters were retrieved
        @param NISOR: int,
            Number of isotopic ratios to be defined in the observation

        Attributes
        ----------
        @attribute H: 1D array
            Altitude levels (km)
        @attribute P: 1D array
            Pressure (atm)
        @attribute T: 1D array
            Temperature (K)
        @attribute N: 1D array
            Number density (m-3)
        @attribute ID: 1D array
            Radtran Gas ID for each of the gases
        @attribute ISO: 1D array
            Radtran isotopologue ID for each of the gases
        @attribute VMR: 2D array
            Volume mixing ratio for each of the retrieved gases
        @attribute P_err: 1D array
            Uncertainty in Pressure (atm)
        @attribute T_err: 1D array
            Uncertainty in Temperature (K)
        @attribute N_err: 1D array
            Uncertainty in Number density (m-3)
        @attribute VMR_err: 2D array
            Uncertainty in Volume mixing ratio for each of the retrieved gases

        @attribute Htan: 1D array
            In case pressure is retrieved, this is the altitude at which the pressure has
            been retrieved for each spectral window (km)
        @attribute P_ret: 2D array
            Retrieved Pressure (atm)
        @attribute T_ret: 2D array
            Retrieved Temperature (K)
        @attribute N_ret: 2D array
            Retrieved Number density (m-3)
        @attribute VMR_ret: 3D array
            Retrieved Volume mixing ratio for each of the retrieved gases
        @attribute P_apr: 2D array
            A priori Pressure (atm)
        @attribute T_apr: 2D array
            A priori Temperature (K)
        @attribute N_apr: 2D array
            A priori Number density (m-3)
        @attribute VMR_apr: 3D array
            A priori Volume mixing ratio for each of the retrieved gases

        @attribute P_reterr: 2D array
            Uncertainty in Retrieved Pressure (atm)
        @attribute T_reterr: 2D array
            Uncertainty in Retrieved Temperature (K)
        @attribute N_reterr: 2D array
            Uncertainty in Retrieved Number density (m-3)
        @attribute VMR_reterr: 3D array
            Uncertainty in Retrieved Volume mixing ratio for each of the retrieved gases
        @attribute P_aprerr: 2D array
            Uncertainty in A priori Pressure (atm)
        @attribute T_aprerr: 2D array
            Uncertainty in A priori Temperature (K)
        @attribute N_aprerr: 2D array
            Uncertainty in A priori Number density (m-3)
        @attribute VMR_aprerr: 3D array
            Uncertainty in A priori Volume mixing ratio for each of the retrieved gases

        @attribute NGEOM: 1D array (NWIN)
            Number of observing geometries (tangent heights) in each spectral window
        @attribute NCONV: 1D array (NWIN)
            Number of spectral points in each spectral window
        @attribute TANHE: 1D array (NGEOM,NWIN)
            Tangent height of each measurement in each spectral window (km)
        @attribute VCONV: 2D array (NCONV,NWIN)
            Wavenumber array in each spectral window
        @attribute MEAS: 3D array (NCONV,NGEOM,NWIN)
            Measured spectrum in each spectral window and each geometry
        @attribute ERRMEAS: 3D array (NCONV,NGEOM,NWIN)
            Uncertainty in Measured spectrum in each spectral window and each geometry
        @attribute SPECMOD: 3D array (NCONV,NGEOM,NWIN)
            Best-fit spectrum in each spectral window and each geometry

        @attribute NGASACT: int
            Number of active gases included in the atmosphere
        @attribute IDACT: 2D array
            Radtrad gas ID for each window
        @attribute ISOACT: 2D array
            Radtrad isotopologue ID for each window
        @attribute SPECMODGCN: 4D array (NCONV,NGEOM,NWIN,NGASACT)
            Contribution of each active gas to the spectra  
        """

        #Input parameters
        self.NAME = NAME
        self.POSITION = POSITION
        self.Latitude = Latitude
        self.Longitude = Longitude
        self.Ls = Ls
        self.Loct = Loct
        self.NP = NP
        self.NGAS = NGAS
        self.NWIN = NWIN     

        # Input the following profiles using the edit_ methods.
        self.H = None #(NP)
        self.H_areoid = None #(NP)
        self.P = None #(NP)
        self.T = None #(NP)
        self.N = None #(NP)
        self.VMR = None #(NP,NGAS)
        self.P_err = None #(NP)
        self.T_err = None #(NP)
        self.N_err = None #(NP)
        self.VMR_err = None #(NP,NGAS)
        self.ID = None #NGAS
        self.ISO = None #NGAS

        self.Htan = None #(NWIN)
        self.P_apr = None #(NP,NWIN)
        self.T_apr = None #(NP,NWIN)
        self.N_apr = None #(NP,NWIN)
        self.VMR_apr = None #(NP,NGAS,NWIN)
        self.P_ret = None #(NP,NWIN)
        self.T_ret = None #(NP,NWIN)
        self.N_ret = None #(NP,NWIN)
        self.VMR_ret = None #(NP,NGAS,NWIN)

        self.P_aprerr = None #(NP,NWIN)
        self.T_aprerr = None #(NP,NWIN)
        self.N_aprerr = None #(NP,NWIN)
        self.VMR_aprerr = None #(NP,NGAS,NWIN)
        self.P_reterr = None #(NP,NWIN)
        self.T_reterr = None #(NP,NWIN)
        self.N_reterr = None #(NP,NWIN)
        self.VMR_reterr = None #(NP,NGAS,NWIN)

        self.NGEOM = None #(NWIN)
        self.NCONV = None #(NWIN)
        self.VCONV = None #(NCONV,NWIN)
        self.MEAS = None #(NCONV,NGEOM,NWIN)
        self.ERRMEAS = None #(NCONV,NGEOM,NWIN)
        self.SPECMOD = None #(NCONV,NGEOM,NWIN)
        self.TANHE = None #(NGEOM,NWIN)
        self.NGASACT = None 
        self.IDACT = None #(NGASACT,NWIN)
        self.ISOACT = None #(NGASACT,NWIN)
        self.SPECMODGCN = None #(NCONV,NGEOM,NGASACT,NWIN)

    #########################################################################################
        
    def read_ret(self, runname, MakePlot=False, runname_atm=None):
        """
        Read the archnemesis .mre file and store the information in the class
        @param runname: 1D array
            Name of the .mre files for each of the spectral windows
        """
        
        if len(runname)!=self.NWIN:
            raise ValueError('error in read_mre() :: Number of elements in runname must be the same as NWIN')

        #Getting the relevant retrieved parameters
        var1ret=[]
        var2ret=[]
        igas = 0
        mgas = 10
        gasID = np.zeros(mgas,dtype='int32')
        isoID = np.zeros(mgas,dtype='int32')
        iT = 0
        iP = 0
        iH = 0
        for i in range(self.NWIN):

            nvar,nxvar,varident,varparam,aprprof,aprerr,retprof,reterr = ans.Files.read_retparam_hdf5(runname[i])

            for j in range(len(nxvar)):
                
                if( (varident[j,0]<50) & (varident[j,0]>0) ): #VMR

                    ivar1 = np.where((var1ret==varident[j,0]) & (var2ret==varident[j,1]))
                    ivar1 = ivar1[0]
                    if len(ivar1)==0:
                        var1ret.append(varident[j,0])
                        var2ret.append(varident[j,1])
                        npro=nxvar[j]
                        gasID[igas] = varident[j,0]
                        isoID[igas] = varident[j,1]
                        igas = igas + 1

                if( (varident[j,0]==0) ): #Temperature

                    ivar1 = np.where((var1ret==varident[j,0]) & (var2ret==varident[j,1]))
                    ivar1 = ivar1[0]
                    if len(ivar1)==0:
                        var1ret.append(varident[j,0])
                        var2ret.append(varident[j,1])
                        npro=nxvar[j]
                        iT = 1

                if( (varident[j,0]==666) ): #Pressure
                    ivar1 = np.where((var1ret==varident[j,0]) & (var2ret==varident[j,1]))
                    ivar1 = ivar1[0]
                    if len(ivar1)==0:
                        var1ret.append(varident[j,0])
                        var2ret.append(varident[j,1])
                        iP = 1
                        
                if( (varident[j,0]==777) ): #Tangent height correction
                    ivar1 = np.where((var1ret==varident[j,0]) & (var2ret==varident[j,1]))
                    ivar1 = ivar1[0]
                    if len(ivar1)==0:
                        var1ret.append(varident[j,0])
                        var2ret.append(varident[j,1])
                        iH = 1


        #Counting the number of gas retrievals
        nvar = len(var1ret)  

        #Checking that both pressure and temperature are retrieved
        #if ( (iT==1) & (iP==0) ):
        #    sys.exit('error in read_mre() :: Retrievals of p-T must be performed together')
        #if ( (iP==1) & (iT==0) ):
        #    sys.exit('error in read_mre() :: Retrievals of p-T must be performed together')

        #Reading the relevant parameters
        self.NP = npro
        self.NGAS = igas
        self.ID = gasID[0:self.NGAS]
        self.ISO = isoID[0:self.NGAS]
        self.Htan = np.zeros(self.NWIN)
        self.T_ret = np.zeros([self.NP,self.NWIN])
        self.P_ret = np.zeros([self.NP,self.NWIN])
        self.VMR_ret = np.zeros([self.NP,self.NGAS,self.NWIN])
        self.T_apr = np.zeros([self.NP,self.NWIN])
        self.P_apr = np.zeros([self.NP,self.NWIN])
        self.VMR_apr = np.zeros([self.NP,self.NGAS,self.NWIN])
        self.T_reterr = np.zeros([self.NP,self.NWIN])
        self.P_reterr = np.zeros([self.NP,self.NWIN])
        self.VMR_reterr = np.zeros([self.NP,self.NGAS,self.NWIN])
        self.T_aprerr = np.zeros([self.NP,self.NWIN])
        self.P_aprerr = np.zeros([self.NP,self.NWIN])
        self.VMR_aprerr = np.zeros([self.NP,self.NGAS,self.NWIN])
        self.VMR = np.zeros([self.NP,self.NGAS])
        self.VMR_err = np.zeros([self.NP,self.NGAS])
        Ptan_apr = np.zeros(self.NWIN)
        Ptan_aprerr = np.zeros(self.NWIN)
        Ptan_ret = np.zeros(self.NWIN)
        Ptan_reterr = np.zeros(self.NWIN)
        htan = np.zeros(self.NWIN)
        Htan_ret = np.zeros(self.NWIN)
        Htan_reterr = np.zeros(self.NWIN)
        for i in range(self.NWIN):

            nvar1,nxvar,varident,varparam,aprprof,aprerr,retprof,reterr = ans.Files.read_retparam_hdf5(runname[i])

            Atmosphere = ans.Atmosphere_0()
            if runname_atm is None:
                Atmosphere.read_hdf5(runname[i])
            else:
                Atmosphere.read_hdf5(runname_atm)
                
            self.H = Atmosphere.H/1.0e3

            for j in range(nvar):

                ivar = np.where((varident[:,0]==var1ret[j]) & (varident[:,1]==var2ret[j]))
                ivar = ivar[0]

                if len(ivar)>0:

                    if var1ret[j]==0:

                        self.T_ret[0:self.NP,i] = retprof[0:self.NP,ivar[0]]
                        self.T_reterr[0:self.NP,i] = reterr[0:self.NP,ivar[0]]
                        self.T_apr[0:self.NP,i] = aprprof[0:self.NP,ivar[0]]
                        self.T_aprerr[0:self.NP,i] = aprerr[0:self.NP,ivar[0]]


                    if ( (var1ret[j]>0) & (var1ret[j]<50) ):

                        igas = np.where( (self.ID==varident[ivar[0],0]) & (self.ISO==varident[ivar[0],1]) )
                        igas = igas[0]
                            
                        self.VMR_ret[0:self.NP,igas[0],i] = retprof[0:self.NP,ivar[0]]
                        self.VMR_reterr[0:self.NP,igas[0],i] = reterr[0:self.NP,ivar[0]]
                        self.VMR_apr[0:self.NP,igas[0],i] = aprprof[0:self.NP,ivar[0]]
                        self.VMR_aprerr[0:self.NP,igas[0],i] = aprerr[0:self.NP,ivar[0]]

                        if varident[ivar[0],2]==51: #The isotopic ratio is retrieved not the VMR
                            gasIDref = int(varparam[ivar[0],0])
                            isoIDref = int(varparam[ivar[0],1])

                            igasref = np.where( (self.ID==gasIDref) & (self.ISO==isoIDref) )[0]
                            
                            self.VMR_ret[0:self.NP,igas[0],i] = retprof[0:self.NP,ivar[0]] * self.VMR_ret[0:self.NP,igasref[0],i]
                            self.VMR_reterr[0:self.NP,igas[0],i] = reterr[0:self.NP,ivar[0]] * self.VMR_reterr[0:self.NP,igasref[0],i]
                            self.VMR_apr[0:self.NP,igas[0],i] = aprprof[0:self.NP,ivar[0]] * self.VMR_apr[0:self.NP,igasref[0],i]
                            self.VMR_aprerr[0:self.NP,igas[0],i] = aprerr[0:self.NP,ivar[0]] * self.VMR_aprerr[0:self.NP,igasref[0],i]
        
                    if var1ret[j]==666:

                        Ptan_ret[i] = retprof[0,ivar[0]]
                        Ptan_reterr[i] = reterr[0,ivar[0]]
                        Ptan_apr[i] = aprprof[0,ivar[0]]
                        Ptan_aprerr[i] = aprerr[0,ivar[0]]
                        htan[i] = varparam[ivar[0],0]
                        
                    if var1ret[j]==777:
                        
                        Htan_ret[i] = retprof[0,ivar[0]]
                        print('HTAN_ret = ',Htan_ret)

        #Using NemesisPy to derive the pressure profiles in hydrostatic equilibrium
        for i in range(self.NWIN):
            Atmosphere = ans.Atmosphere_0()
            if runname_atm is None:
                Atmosphere.read_hdf5(runname[i])
            else:
                Atmosphere.read_hdf5(runname_atm)
            
            self.Latitude = Atmosphere.LATITUDE
            self.Longitude = Atmosphere.LONGITUDE

            if htan[i]!=0.0:

                if iT==1:
                    Atmosphere.edit_T(self.T_ret[0:self.NP,i])

                if iP==1:
                    Atmosphere.adjust_hydrostatP(htan[i]*1.0e3,Ptan_ret[i]*101325.)
                Atmosphere.calc_rho()
                N_A = 6.022e23

                self.Htan[i] = htan[i]
                self.P_ret[0:self.NP,i] = Atmosphere.P/101325.

                if iT==1:
                    Atmosphere.edit_T(self.T_apr[0:self.NP,i])
                if iP==1:
                    Atmosphere.adjust_hydrostatP(htan[i]*1.0e3,Ptan_apr[i]*101325.)

                self.P_apr[0:self.NP,i] = Atmosphere.P/101325.

        #print(Ptan_apr,Ptan_ret)

        #Calculating the altitudes above the Martian areoid
        #self.calc_Hareoid(runname[0])

        #Scaling the uncertainties with the approach of Alday et al. (2019)
        #self.scale_reterr(0,0)
        #self.scale_reterr(1,1)
        #self.scale_reterr(1,2)
        #self.scale_reterr(1,3)
        #self.scale_reterr(1,4)
        #self.scale_reterr(2,1)
        #self.scale_reterr(2,2)
        #self.scale_reterr(2,3)


        #Combining the profiles from the different windows
        #self.combine_profiles(0,0) #Temperature
        #self.combine_profiles(1,1) #H2O
        #self.combine_profiles(1,2) #H2O
        #self.combine_profiles(1,3) #H2O
        #self.combine_profiles(1,4) #H2O
        #self.combine_profiles(2,1) #CO2
        #self.combine_profiles(2,2) #CO2
        #self.combine_profiles(2,3) #CO2
        #self.combine_profiles(44,0) #HO2
        #self.combine_profiles(13,0) #OH
        #self.combine_profiles(132,0) #ClO2

        #Combining the retrieved pressure
        
        if iP==1: 
            itan = np.zeros(self.NWIN,dtype='int32')
            for i in range(self.NWIN):
                itan[i] = np.argmin(np.abs(self.H-self.Htan[i]))

            #if len(np.unique(itan))>1:
            #    sys.exit('error :: the height for the pressure retrieval must be the same in all spectral windows')

            Pnew,sigmam,sigmad = wmean(np.log(Ptan_ret),Ptan_reterr/Ptan_ret)
            Pnew = np.exp(Pnew)

            #Calculating pressure at all pressure levels based on hydrostatic equilibrium
            Atmosphere = ans.Atmosphere_0(runname=runname[0])
            if runname_atm is None:
                Atmosphere.read_hdf5(runname[0])
            else:
                Atmosphere.read_hdf5(runname_atm)
            if iT==1:
                self.scale_reterr(0,0)
                self.combine_profiles(0,0)
                Atmosphere.edit_T(self.T[0:self.NP])
            Atmosphere.adjust_hydrostatP(self.Htan[0]*1.0e3,Pnew*101325.)
            self.P= Atmosphere.P/101325.

    #########################################################################################

    def read_spec(self, runname, MakePlot=False):
        """
        Read the .spx and .mre files and store the measured and modelled spectra
        @param runname: 1D array
            Name of the .mre files for each of the spectral windows
        """

        from archnemesis import Measurement_0

        self.NWIN = len(runname)

        mconv = 3000
        mgeom = 150
        mgas = 10

        NGASACT = np.zeros(self.NWIN,dtype='int32')
        NCONV = np.zeros(self.NWIN,dtype='int32')
        NGEOM = np.zeros(self.NWIN,dtype='int32')
        IDACT = np.zeros([mgas,self.NWIN],dtype='int32')
        ISOACT = np.zeros([mgas,self.NWIN],dtype='int32')
        VCONV = np.zeros([mconv,self.NWIN])
        MEAS = np.zeros([mconv,mgeom,self.NWIN])
        ERRMEAS = np.zeros([mconv,mgeom,self.NWIN])
        SPECMOD = np.zeros([mconv,mgeom,self.NWIN])
        SPECMODGCN = np.zeros([mconv,mgeom,mgas,self.NWIN])
        TANHE = np.zeros([mgeom,self.NWIN])
        for i in range(self.NWIN):

            Measurement = ans.Files.read_bestfit_hdf5(runname[i])

            self.Latitude = Measurement.LATITUDE
            self.Longitude = Measurement.LONGITUDE

            NGEOM[i] = Measurement.NGEOM
            NCONV[i] = Measurement.NCONV[0]
            TANHE[0:NGEOM[i],i] = Measurement.TANHE[0:NGEOM[i],0]
            VCONV[0:NCONV[i],i] = Measurement.VCONV[0:NCONV[i],0]
            MEAS[0:NCONV[i],0:NGEOM[i],i] = Measurement.MEAS[0:NCONV[i],0:NGEOM[i]]
            ERRMEAS[0:NCONV[i],0:NGEOM[i],i] = Measurement.ERRMEAS[0:NCONV[i],0:NGEOM[i]]
            SPECMOD[0:NCONV[i],0:NGEOM[i],i] = Measurement.SPECMOD[0:NCONV[i],0:NGEOM[i]]

            #Reading the .gcn file to get the cotribution from each gas
            #NGAS1,gasID1,isoID1,NGEOM1,NCONV1,VCONV1,SPECMODGCN1 = read_gcn(runname[i])
            #NGASACT[i] = NGAS1
            #IDACT[0:NGASACT[i],i] = gasID1[:]
            #ISOACT[0:NGASACT[i],i] = isoID1[:]
            #SPECMODGCN[0:NCONV[i],0:NGEOM[i],0:NGASACT[i],i] = SPECMODGCN1[:,:,:]

        self.NGASACT = NGASACT
        self.IDACT = IDACT
        self.ISOACT = ISOACT
        self.NCONV = NCONV
        self.NGEOM = NGEOM
        self.VCONV = VCONV[0:NCONV.max(),:]
        self.MEAS = MEAS[0:NCONV.max(),0:NGEOM.max(),:]
        self.ERRMEAS = ERRMEAS[0:NCONV.max(),0:NGEOM.max(),:]
        self.SPECMOD = SPECMOD[0:NCONV.max(),0:NGEOM.max(),:]
        self.SPECMODGCN = SPECMODGCN[0:NCONV.max(),0:NGEOM.max(),0:NGASACT.max(),:]
        self.TANHE = TANHE[0:NGEOM.max(),:]

    #########################################################################################

    def scale_errmeas(self, IWIN=0):

        """
        Scale the measurement uncertainty of the spectra to get a reduced chi-squared of 1
        """

        for i in range(self.NGEOM[IWIN]):
            
            #Selecting only the values in which the measured transmission is >0.03 (otherwise it is assumed the signal is saturated)
            iwave = np.where(self.MEAS[0:self.NCONV[IWIN],i,IWIN]>0.03)[0]
            #chisq_v1 = np.sum( (self.MEAS[0:self.NCONV[IWIN],i,IWIN]-self.SPECMOD[0:self.NCONV[IWIN],i,IWIN])**2. ) / np.sum( (self.ERRMEAS[0:self.NCONV[IWIN],i,IWIN])**2. )
            chisq_v1 = np.sum( (self.MEAS[iwave,i,IWIN]-self.SPECMOD[iwave,i,IWIN])**2. ) / np.sum( (self.ERRMEAS[iwave,i,IWIN])**2. )
            self.ERRMEAS[0:self.NCONV[IWIN],i,IWIN] = self.ERRMEAS[0:self.NCONV[IWIN],i,IWIN] * np.sqrt(chisq_v1)

    #########################################################################################

    def calc_errmeas(self, IWIN=0):

        """
        Calculate the measurement uncertainty based on the residuals between measurement and best fit
        """

        for i in range(self.NGEOM[IWIN]):

            #Calculating residuals      
            residuals = self.MEAS[0:self.NCONV[IWIN],i,IWIN]-self.SPECMOD[0:self.NCONV[IWIN],i,IWIN]
            
            #Smoothing residuals
            kernel_size = 5
            kernel = np.ones(kernel_size) / kernel_size
            residuals_convolved = np.convolve(np.abs(residuals), kernel, mode='same')

            #Calculating chi-squared
            chisq_v1 = np.sum( (residuals)**2. ) / np.sum( (residuals_convolved)**2. )
            residuals_convolved = residuals_convolved * np.sqrt(chisq_v1)

            self.ERRMEAS[0:self.NCONV[IWIN],i,IWIN] = residuals_convolved

    #########################################################################################

    def calc_baseline_polyfit(self, Filename):
        '''
        Normalise the spectrum based on the polynomial fit 
        '''

        NWIN = len(Filename)

        mconv = 1000
        mgeom = 150
        polyfit = np.zeros((mconv,mgeom,NWIN))
        for i in range(NWIN):
            #lat,lon,ngeom,ny,wave,specret,specmeas,specerrmeas,nx,varident,nxvar,varparam,aprprof,aprerr,retprof,reterr = read_mre_nemesis(Filename[i])
            nvar,nxvar,varident,varparam,aprprof,aprerr,retprof,reterr = ans.Files.read_retparam_hdf5(Filename[i])
            Measurement = ans.Files.read_bestfit_hdf5(Filename[i])

            for j in range(len(nxvar)):

                if(varident[j,0]==231):  #Polynomial fit

                     ngeom = int(varparam[j,0])
                     poldegree = int(varparam[j,1])
                     COEFF = np.zeros((ngeom,poldegree+1))
                     ix = 0
                     for igeom in range(ngeom):
                        for ideg in range(poldegree+1):
                            COEFF[igeom,ideg] = retprof[ix,j]
                            ix = ix + 1
            
            for igeom in range(ngeom):
                for ideg in range(poldegree+1):
                    polyfit[0:Measurement.NCONV[igeom],igeom,i] = polyfit[0:Measurement.NCONV[igeom],igeom,i] + COEFF[igeom,ideg]*(Measurement.VCONV[:,igeom]-Measurement.VCONV[0,igeom])**ideg

        return polyfit

    #########################################################################################

    def read_ils(self, Filename):
        '''
        Read the .mre file and get the parameters describing the ILS
        '''

        NWIN = len(Filename)

        ils_par = np.zeros((7,NWIN))
        ils_err = np.zeros((7,NWIN))
        for i in range(NWIN):
            #lat,lon,ngeom,ny,wave,specret,specmeas,specerrmeas,nx,varident,nxvar,varparam,aprprof,aprerr,retprof,reterr = read_mre_nemesis(Filename[i])
            nvar,nxvar,varident,varparam,aprprof,aprerr,retprof,reterr = ans.Files.read_retparam_hdf5(Filename[i])

            for j in range(len(nxvar)):

                if(varident[j,0]==229):  #ILS fit

                    ils_par[:,i] = retprof[0:nxvar[j],j]
                    ils_err[:,i] = reterr[0:nxvar[j],j]

        return ils_par,ils_err

    #########################################################################################

    def write_spx(self, runname, IWIN=0):

        """
        Based on the spectra saved on this class, it writes the .spx file
        @param runname: 1D array
            Name of the Nemesis run
        """

        fspx = open(runname+'.spx','w')
        inst_fwhm = -1.
        fspx.write('%7.5f \t %7.4f \t %7.4f \t %i \n' % (inst_fwhm,self.Latitude,self.Longitude,self.NGEOM[IWIN]))
        
        for i in range(self.NGEOM[IWIN]):
            fspx.write('\t %i \n' % (self.NCONV[IWIN]))
            fspx.write('\t %i \n' % (1))
            dummy1 = -1.0
            dummy2 = 180.0
            dummy3 = 1.0
            if (self.NGEOM[IWIN])==1:
                tanhe1 = self.TANHE[0,IWIN]
            else:
                tanhe1 = self.TANHE[i,IWIN]

            fspx.write('\t %7.4f \t %7.4f \t %7.3f \t %7.4f \t %7.4f \t %7.4f \t \n' % (self.Latitude,self.Longitude,tanhe1,dummy1,dummy2,dummy3))
            for k in range(self.NCONV[IWIN]):
                fspx.write('\t %10.5f \t %20.7f \t %20.7f \n' % (self.VCONV[k,IWIN],self.MEAS[k,i,IWIN],self.ERRMEAS[k,i,IWIN]))

        fspx.close()

    #########################################################################################

    def calc_Hareoid(self, runname):

        """
        Calculate the altitude wrt the Martian areoid based on the information in the .tgo file
        @param runname: 1D array
            Name of the Nemesis run
        """

        lat,lon,Ls,Loct,nacq,tanhe,tanhemcd,latacq,lonacq = read_tgo(runname)

        self.Latitude = lat
        self.Longitude = lon
        self.Ls = Ls
        self.Loct = Loct

        from scipy.interpolate import interp1d

        f = interp1d(tanhe,tanhemcd)
        H_areoid = f(self.H)
        self.H_areoid = H_areoid

    #########################################################################################

    def scale_reterr(self,varID,isoID,MakePlot=False):

        """
        Adjust the retrieved uncertainties based on the a priori ones, using the approach of Alday et al. (2019)
        @param varID :: Nemesis Variable ID (0 - Temperature ; >0 - Gas VMR ; <0 - Aerosol density)
        @param isoID :: Nemesis isotopologue ID
        """

        if MakePlot==True:
            fig,ax1 = plt.subplots(1,1,figsize=(4,6))
            colors = ['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown','tab:gray']

        if varID==0:

            #Re-scaling uncertainty in T
            for IWIN in range(self.NWIN):

                reterr = np.zeros(self.NP)
                reterr[:] = 1./ np.sqrt( 1./self.T_reterr[0:self.NP,IWIN]**2. - 1./self.T_aprerr[0:self.NP,IWIN]**2. )

                #Checking for NaN or Inf values (filled with a very large error)
                iin = np.where(np.isnan(reterr)==True)
                iin = iin[0]
                if len(iin)>0:
                    reterr[iin] = 100.
                iin = np.where(np.isinf(reterr)==True)
                iin = iin[0]
                if len(iin)>0:
                    reterr[iin] = 100.

                self.T_reterr[0:self.NP,IWIN] = reterr[:]

                if MakePlot==True:
                    ax1.errorbar(self.T_ret[:,IWIN],self.H,c=colors[IWIN],xerr=reterr)


        elif varID>0:

            #Re-scaling uncertainty in VMR
            igas = -1
            for i in range(self.NGAS):
                if((self.ID[i]==varID) & (self.ISO[i]==isoID)):
                    igas = i    
                            
            if igas!=-1:

                for IWIN in range(self.NWIN):

                    reterr = np.zeros(self.NP)

                    reterr1 = self.VMR_reterr[0:self.NP,igas,IWIN] / self.VMR_ret[0:self.NP,igas,IWIN]
                    aprerr1 = self.VMR_aprerr[0:self.NP,igas,IWIN] / self.VMR_apr[0:self.NP,igas,IWIN]

                    reterr[:] = 1./ np.sqrt( 1./reterr1**2. - 1./aprerr1**2. )

                    #Checking for NaN or Inf values (filled with a very large error)
                    iin = np.where(np.isnan(reterr)==True)
                    iin = iin[0]
                    if len(iin)>0:
                        reterr[iin] = 1000.
                    iin = np.where(np.isinf(reterr)==True)
                    iin = iin[0]
                    if len(iin)>0:
                        reterr[iin] = 1000.

                    self.VMR_reterr[0:self.NP,igas,IWIN] = reterr * self.VMR_ret[0:self.NP,igas,IWIN]

                    if MakePlot==True:
                        ax1.errorbar(self.VMR_ret[0:self.NP,igas,IWIN],self.H,c=colors[IWIN],xerr=self.VMR_reterr[0:self.NP,igas,IWIN])



        if MakePlot==True:
            ax1.grid()
            plt.tight_layout()
            plt.show()

    #########################################################################################

    def combine_profiles(self,varID,isoID,MakePlot=False,CorrectUncertainty=True):

        """
        Combine the profiles from several spectral windows, using the approach of Alday et al. (2019)
        @param varID :: Nemesis Variable ID (0 - Temperature ; >0 - Gas VMR ; <0 - Aerosol density)
        @param isoID :: Nemesis isotopologue ID

        Optinal inputs:
        @param CorrectUncertainty :: If True, then the uncertainties associated with the profile are calculated
                                     using the maximum of the propagated errors or the standard deviation between
                                     the profiles (e.g. Alday et al., 2019). If False, then it is just the propagation
                                     of the retrieved uncertainties that is used

        """

        if varID==0:

            #Calculating the average temperature
            tmean = np.zeros(self.NP)
            terr = np.zeros(self.NP)
            for i in range(self.NP):

                x = np.zeros(self.NWIN)
                sigmax = np.zeros(self.NWIN)
                x[:] = self.T_ret[i,:]
                sigmax[:] = self.T_reterr[i,:]

                xmean,sigmam,sigmad = wmean(x,sigmax)
                tmean[i] = xmean
                if CorrectUncertainty==True:
                    sigmat = [sigmam,sigmad]
                else:
                    sigmat = [sigmam]
                terr[i] = np.max(sigmat)

            self.T = tmean
            self.T_err = terr
            

        elif varID>0:

            #Re-scaling uncertainty in VMR
            igas = -1
            for i in range(self.NGAS):
                if((self.ID[i]==varID) & (self.ISO[i]==isoID)):
                    igas = i

            vmrmean = np.zeros(self.NP)
            vmrerr = np.zeros(self.NP)
            for i in range(self.NP):

                x = np.zeros(self.NWIN)
                sigmax = np.zeros(self.NWIN)
                
                x[:] = np.log(self.VMR_ret[i,igas,:])
                sigmax[:] = self.VMR_reterr[i,igas,:]/self.VMR_ret[i,igas,:]

                izero = np.where(self.VMR_reterr[i,igas,:]==0.0)
                izero = izero[0]
                x[izero] = 1.
                sigmax[izero] = 1000000.

                xmean,sigmam,sigmad = wmean(x,sigmax)
                vmrmean[i] = np.exp(xmean)
                if CorrectUncertainty==True:
                    sigmat = [sigmam,sigmad]
                else:
                    sigmat = [sigmam]
                vmrerr[i] = np.max(sigmat) * vmrmean[i]

            self.VMR[:,igas] = vmrmean
            self.VMR_err[:,igas] = vmrerr

    #########################################################################################

    def calc_chisq(self,IWIN=0):

        chisq = np.zeros(self.NGEOM[IWIN])
        for IGEOM in range(self.NGEOM[IWIN]):
            chisq[IGEOM] = np.sum( (self.MEAS[0:self.NCONV[IWIN],IGEOM,IWIN]-self.SPECMOD[0:self.NCONV[IWIN],IGEOM,IWIN])**2.  ) / np.sum((self.ERRMEAS[0:self.NCONV[IWIN],IGEOM,IWIN])**2.)

        return chisq

    #########################################################################################

    def plot_ret(self,H_extra=np.zeros(10),P_extra=np.zeros(10),T_extra=np.zeros(10),areoid=True):

        fig,(ax1,ax2) = plt.subplots(1,2,figsize=(8,5))

        for i in range(self.NWIN):

            if areoid==True:
                ax1.fill_betweenx(self.H_areoid,self.T_ret[:,i]-self.T_reterr[:,i],self.T_ret[:,i]+self.T_reterr[:,i],alpha=0.3)
                ax1.plot(self.T_ret[:,i],self.H_areoid)

                ax2.fill_betweenx(self.H_areoid,self.P_ret[:,i]-self.P_reterr[:,i],self.P_ret[:,i]+self.P_reterr[:,i],alpha=0.3)
                ax2.plot(self.P_ret[:,i],self.H_areoid)  
                ax2.set_xscale('log')
            else:
                ax1.fill_betweenx(self.H,self.T_ret[:,i]-self.T_reterr[:,i],self.T_ret[:,i]+self.T_reterr[:,i],alpha=0.3)
                ax1.plot(self.T_ret[:,i],self.H)

                ax2.fill_betweenx(self.H,self.P_ret[:,i]-self.P_reterr[:,i],self.P_ret[:,i]+self.P_reterr[:,i],alpha=0.3)
                ax2.plot(self.P_ret[:,i],self.H)  
                ax2.set_xscale('log')

        #Plotting extra parameters if required
        if np.sum(P_extra)!=0.0:
            ax2.plot(P_extra,H_extra,c='black')
        if np.sum(T_extra)!=0.0:
            ax1.plot(T_extra,H_extra,c='black')

        ax1.set_xlabel('Temperature (K)')
        ax2.set_xlabel('Pressure (atm)')
        ax1.set_ylabel('Altitude (km)')
        ax2.set_ylabel('Altitude (km)')
        ax1.grid()
        ax2.grid()
        plt.tight_layout()

        for j in range(self.NGAS):
            fig,ax1=plt.subplots(1,1,figsize=(4,5))

            label1 = ans.gas_info[str(self.ID[j])]['name']
            if self.ISO[j]!=0:
                label1 = label1+' ('+str(self.ISO[j])+')'
            ax1.set_title(label1)

            for i in range(self.NWIN):
                xfac = 1.0 #ppmv
                ax1.fill_betweenx(self.H,(self.VMR_ret[:,j,i]-self.VMR_reterr[:,j,i])*xfac,(self.VMR_ret[:,j,i]+self.VMR_reterr[:,j,i])*xfac,alpha=0.3)
                ax1.plot(self.VMR_ret[:,j,i]*xfac,self.H)
            ax1.set_xlabel('Volume mixing ratio')
            ax1.set_ylabel('Altitude (km)')
            ax1.grid()
            plt.tight_layout()

        plt.show()

    #########################################################################################

    def plot_spec(self,TANHE=[20.,50.,80.],IWIN=0):

        #fig,(ax1,ax2,ax3) = plt.subplots(3,1,figsize=(12,7))
        fig = plt.figure(figsize=(12,10))
        ax31 = plt.subplot2grid((12, 1), (11, 0), rowspan=1)

        ax1 = plt.subplot2grid((12, 1), (0, 0), rowspan=3,sharex=ax31)
        ax2 = plt.subplot2grid((12, 1), (4, 0), rowspan=3,sharex=ax31)
        ax3 = plt.subplot2grid((12, 1), (8, 0), rowspan=3,sharex=ax31)
        ax11 = plt.subplot2grid((12, 1), (3, 0), rowspan=1,sharex=ax31)
        ax21 = plt.subplot2grid((12, 1), (7, 0), rowspan=1,sharex=ax31)

        igeom = np.argmin( np.abs(self.TANHE[0:self.NGEOM[IWIN],IWIN] - TANHE[2]) )
        tanhe0 = igeom

        offset=(self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN].max()-self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN].min())*0.5
        #for i in range(self.NGASACT[IWIN]):
            #label1 = gas_info[str(self.IDACT[i,IWIN])]['name']
            #if self.ISOACT[i,IWIN]!=0:
            #    label1 = label1+' ('+str(self.ISOACT[i,IWIN])+')'
            #ax1.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],self.SPECMODGCN[0:self.NCONV[IWIN],igeom,i,IWIN]+offset,label=label1)
        ax1.scatter(self.VCONV[0:self.NCONV[IWIN],IWIN],self.MEAS[0:self.NCONV[IWIN],igeom,IWIN],color='black',s=2.)
        ax1.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN],color='tab:green')

        ax11.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],(self.MEAS[0:self.NCONV[IWIN],igeom,IWIN]-self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN]),color='tab:green')

        igeom = np.argmin( np.abs(self.TANHE[0:self.NGEOM[IWIN],IWIN] - TANHE[1]) )
        tanhe0 = igeom
        offset=(self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN].max()-self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN].min())*0.5
        #for i in range(self.NGASACT[IWIN]):
        #    label1 = gas_info[str(self.IDACT[i,IWIN])]['name']
        #    if self.ISOACT[i,IWIN]!=0:
        #        label1 = label1+' ('+str(self.ISOACT[i,IWIN])+')'
        #    ax2.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],self.SPECMODGCN[0:self.NCONV[IWIN],igeom,i,IWIN]+offset,label=label1)
        ax2.scatter(self.VCONV[0:self.NCONV[IWIN],IWIN],self.MEAS[0:self.NCONV[IWIN],igeom,IWIN],color='black',s=2.)
        ax2.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN],color='tab:green')

        ax21.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],(self.MEAS[0:self.NCONV[IWIN],igeom,IWIN]-self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN]),color='tab:green')

        igeom = np.argmin( np.abs(self.TANHE[0:self.NGEOM[IWIN],IWIN] - TANHE[0]) )
        tanhe0 = igeom
        offset=(self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN].max()-self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN].min())*0.5
        #for i in range(self.NGASACT[IWIN]):
        #    label1 = gas_info[str(self.IDACT[i,IWIN])]['name']
        #    if self.ISOACT[i,IWIN]!=0:
        #        label1 = label1+' ('+str(self.ISOACT[i,IWIN])+')'
        #    ax3.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],self.SPECMODGCN[0:self.NCONV[IWIN],igeom,i,IWIN]+offset,label=label1)
        ax3.scatter(self.VCONV[0:self.NCONV[IWIN],IWIN],self.MEAS[0:self.NCONV[IWIN],igeom,IWIN],color='black',s=2.)
        ax3.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN],color='tab:green')

        ax31.plot(self.VCONV[0:self.NCONV[IWIN],IWIN],(self.MEAS[0:self.NCONV[IWIN],igeom,IWIN]-self.SPECMOD[0:self.NCONV[IWIN],igeom,IWIN]),color='tab:green')

        ax1.legend()
        ax1.grid()
        ax2.grid()
        ax3.grid()

        #ax1.xaxis.set_visible(False)
 
        #ax11.set_ylim(-0.03,0.03)
        #ax21.set_ylim(-0.03,0.03)
        #ax31.set_ylim(-0.03,0.03)

        ax31.set_xlabel('Wavenumber (cm$^{-1}$)')
        ax1.set_ylabel('Transmission')
        ax2.set_ylabel('Transmission')
        ax3.set_ylabel('Transmission')

        #plt.subplots_adjust(left=0.08,bottom=0.05,right=0.95,top=0.95,wspace=0.5,hspace=0.5)
        plt.tight_layout()
        plt.show()

    #########################################################################################

    def plot_chisq(self,IWIN=0):
        
        fig,(ax1) = plt.subplots(1,1,figsize=(3,5))

        chisq = np.zeros(self.NGEOM[IWIN])
        for IGEOM in range(self.NGEOM[IWIN]):
            chisq[IGEOM] = np.sum( (self.MEAS[0:self.NCONV[IWIN],IGEOM,IWIN]-self.SPECMOD[0:self.NCONV[IWIN],IGEOM,IWIN])**2.  ) / np.sum((self.ERRMEAS[0:self.NCONV[IWIN],IGEOM,IWIN])**2.)

        ax1.plot(chisq,self.H[0:self.NP-1])

        ax1.grid()
        plt.tight_layout()
        plt.show()

    #########################################################################################

    def write_file(self,filename,varID,isoID):

        """
        Write the vertical profiles into an output file
        @param varID :: Nemesis Variable ID (0 - Temperature ; >0 - Gas VMR ; <0 - Aerosol density)
        @param isoID :: Nemesis isotopologue ID
        """

        f = open(filename,'w')

        header = ['Lat','Lon','Ls','LocalTime']
        f.write('\t %s \t %s \t %s \t %s \n' % (header[0],header[1],header[2],header[3]))
        f.write('\t %7.4f \t %7.4f \t %7.4f \t %7.4f \n' % (self.Latitude,self.Longitude,self.Ls,self.Loct))

        if varID==0:

            header = ['H_ellipsoid(km)','H_areoid(km)','Pressure (atm)','T(K)','T_err(K)']
            f.write('\t %s \t %s \t %s \t %s \t %s \n' % (header[0],header[1],header[2],header[3],header[4]))
            for i in range(self.NP):
                f.write('\t %7.4f \t %7.4f \t %7.6e \t %7.4f \t %7.4f \n' % (self.H[i],self.H_areoid[i],self.P[i],self.T[i],self.T_err[i]))

        elif varID>0:

            igas = np.where( (self.ID==varID) & (self.ISO==isoID) )
            igas = igas[0]

            header = ['H_ellipsoid(km)','H_areoid(km)','VMR','VMR_err']
            f.write('\t %s \t %s \t %s \t %s \n' % (header[0],header[1],header[2],header[3]))
            for i in range(self.NP):
                f.write('\t %7.4f \t %7.4f \t %7.4e \t %7.4e \n' % (self.H[i],self.H_areoid[i],self.VMR[i,igas],self.VMR_err[i,igas]))

        f.close()

    #########################################################################################

    def calc_isoratio(self,GASID,ISOH,ISOL=1):

        """
        Calculate the isotopic ratios with respect to the standard values using the mean profiles in VMR
            GASID :: Radtran ID of the gas
            ISOH :: Isotope ID of the heavy isotopologue
            ISOL :: Isotope ID of the light isotolopogue (typically 1)
        """

        VPDB_c13 = 0.0112372
        VSMOW_o18 = 2005.2e-6
        VSMOW_o17 = 379.9e-6

        if GASID==2:
            print('Calculating CO2 isotopic ratio')

            if ISOL==1:
                if ISOH==2:
                    print('(13C)/(12C) ratio in CO2')
                    isoratio = np.zeros(self.NP)
                    isoratioerr = np.zeros(self.NP)

                    iisoh = np.where( (self.ID==GASID) & (self.ISO==ISOH) )
                    iisoh = iisoh[0]
                    iisol = np.where( (self.ID==GASID) & (self.ISO==ISOL) )
                    iisol = iisol[0]

                    isoratio = (self.VMR[:,iisoh] / self.VMR[:,iisol]) / VPDB_c13
                    isoratioerr = isoratio * np.sqrt( (self.VMR_err[:,iisoh]/self.VMR[:,iisoh])**2. +  (self.VMR_err[:,iisol]/self.VMR[:,iisol])**2.)

                elif ISOH==3:
                    print('(18O)/(16O) ratio in CO2')
                    isoratio = np.zeros(self.NP)
                    isoratioerr = np.zeros(self.NP)

                    iisoh = np.where( (self.ID==GASID) & (self.ISO==ISOH) )
                    iisoh = iisoh[0]
                    iisol = np.where( (self.ID==GASID) & (self.ISO==ISOL) )
                    iisol = iisol[0]

                    isoratio = (self.VMR[:,iisoh] / self.VMR[:,iisol]) / (2.0*VSMOW_o18)
                    isoratioerr = isoratio * np.sqrt( (self.VMR_err[:,iisoh]/self.VMR[:,iisoh])**2. +  (self.VMR_err[:,iisol]/self.VMR[:,iisol])**2.)

                elif ISOH==4:
                    print('(17O)/(16O) ratio in CO2')
                    isoratio = np.zeros(self.NP)
                    isoratioerr = np.zeros(self.NP)

                    iisoh = np.where( (self.ID==GASID) & (self.ISO==ISOH) )
                    iisoh = iisoh[0]
                    iisol = np.where( (self.ID==GASID) & (self.ISO==ISOL) )
                    iisol = iisol[0]

                    isoratio = (self.VMR[:,iisoh] / self.VMR[:,iisol]) / (2.0*VSMOW_o17)
                    isoratioerr = isoratio * np.sqrt( (self.VMR_err[:,iisoh]/self.VMR[:,iisoh])**2. +  (self.VMR_err[:,iisol]/self.VMR[:,iisol])**2.)


        if GASID==5:
            print('Calculating CO isotopic ratio')

            if ISOL==1:
                if ISOH==2:
                    print('(13C)/(12C) ratio in CO')
                    isoratio = np.zeros(self.NP)
                    isoratioerr = np.zeros(self.NP)

                    iisoh = np.where( (self.ID==GASID) & (self.ISO==ISOH) )
                    iisoh = iisoh[0]
                    iisol = np.where( (self.ID==GASID) & (self.ISO==ISOL) )
                    iisol = iisol[0]

                    isoratio = (self.VMR[:,iisoh] / self.VMR[:,iisol]) / VPDB_c13
                    isoratioerr = isoratio * np.sqrt( (self.VMR_err[:,iisoh]/self.VMR[:,iisoh])**2. +  (self.VMR_err[:,iisol]/self.VMR[:,iisol])**2.)

                elif ISOH==3:
                    print('(18O)/(16O) ratio in CO')
                    isoratio = np.zeros(self.NP)
                    isoratioerr = np.zeros(self.NP)

                    iisoh = np.where( (self.ID==GASID) & (self.ISO==ISOH) )
                    iisoh = iisoh[0]
                    iisol = np.where( (self.ID==GASID) & (self.ISO==ISOL) )
                    iisol = iisol[0]

                    isoratio = (self.VMR[:,iisoh] / self.VMR[:,iisol]) / VSMOW_o18
                    isoratioerr = isoratio * np.sqrt( (self.VMR_err[:,iisoh]/self.VMR[:,iisoh])**2. +  (self.VMR_err[:,iisol]/self.VMR[:,iisol])**2.)

                elif ISOH==4:
                    print('(17O)/(16O) ratio in CO')
                    isoratio = np.zeros(self.NP)
                    isoratioerr = np.zeros(self.NP)

                    iisoh = np.where( (self.ID==GASID) & (self.ISO==ISOH) )
                    iisoh = iisoh[0]
                    iisol = np.where( (self.ID==GASID) & (self.ISO==ISOL) )
                    iisol = iisol[0]

                    isoratio = (self.VMR[:,iisoh] / self.VMR[:,iisol]) / VSMOW_o17
                    isoratioerr = isoratio * np.sqrt( (self.VMR_err[:,iisoh]/self.VMR[:,iisoh])**2. +  (self.VMR_err[:,iisol]/self.VMR[:,iisol])**2.)


        return isoratio,isoratioerr
    
###############################################################################################

def wmean(x,sigmax):

    """
    FUNCTION NAME : wmean()

    DESCRIPTION : This function calculates the weighted mean and errors of a set of points.
                  The errors are calculated in two ways:

                    - sigmam :: Uncertainty derived from the propagation of errors
                    - sigmad :: Uncertainty derived from the variation of points wrt weighted average

    INPUTS :

        x :: Data points
        sigmax :: Uncertainty in each of the points

    OPTIONAL INPUTS: none

    OUTPUTS :

        xmean :: Weighted average
        sigmam :: Uncertainty derived from the propagation of errors
        sigmad :: Uncertainty derived from the variation of points wrt weighted average

    CALLING SEQUENCE:

        xmean,sigmam,sigmad = wmean(x,sigmax)

    MODIFICATION HISTORY : Juan Alday (29/04/2019)

    """

    if len(x)==1:
        xmean  = x
        sigmam = sigmax
        sigmad = sigmax
    else:
        nx = len(x)
        weight = 1.0/sigmax**2.
        suma = sum(weight)
        sumx = sum(weight*x)
        xmean = sumx/suma
        sigmam = np.sqrt(1./suma)
        sigmad = np.sqrt(nx*sum(weight*(x-xmean)**2.)/((nx-1)*suma))

    return xmean,sigmam,sigmad

